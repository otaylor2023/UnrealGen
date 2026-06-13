#include "UEBridgeEngineSubsystem.h"

#include "AIController.h"
#include "Navigation/PathFollowingComponent.h"
#include "Animation/AnimInstance.h"
#include "CollisionQueryParams.h"
#include "Components/PrimitiveComponent.h"
#include "Components/SceneCaptureComponent2D.h"
#include "GameFramework/Controller.h"
#include "Kismet/GameplayStatics.h"
#include "Misc/DateTime.h"
#include "Dom/JsonObject.h"
#include "Dom/JsonValue.h"
#include "Engine/Engine.h"
#include "Engine/SceneCapture2D.h"
#include "Engine/TextureRenderTarget2D.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "Components/ChildActorComponent.h"
#include "GameFramework/Character.h"
#include "GameFramework/CharacterMovementComponent.h"
#include "Components/CapsuleComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "IPAddress.h"
#include "IImageWrapper.h"
#include "IImageWrapperModule.h"
#include "Interfaces/IPv4/IPv4Endpoint.h"
#include "Misc/Base64.h"
#include "Misc/FileHelper.h"
#include "Modules/ModuleManager.h"
#include "Policies/CondensedJsonPrintPolicy.h"
#include "RenderingThread.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"
#include "SocketSubsystem.h"
#include "Sockets.h"
#include "UObject/UnrealType.h"
#include "Components/DirectionalLightComponent.h"
#include "Components/ExponentialHeightFogComponent.h"
#include "Components/SkyAtmosphereComponent.h"
#include "Components/SkyLightComponent.h"
#include "Engine/DirectionalLight.h"
#include "Engine/ExponentialHeightFog.h"
#include "Engine/SkyLight.h"
#include "Engine/SkeletalMesh.h"

static TAutoConsoleVariable<int32> CVarUEBridgePort(
	TEXT("ue.bridge.Port"),
	8765,
	TEXT("TCP listen port for the Python JSON bridge (restart editor or disable/re-enable plugin to rebind after change)."));

namespace
{
	const TCHAR* DefaultCharacterClassPath = TEXT("/Game/Characters/mw_characters/military_person/swat_guy_BP.swat_guy_BP_C");
	const TCHAR* BridgeVersion = TEXT("0.7.9");
	const int32 SegClassSky = 1;
	const int32 SegClassGround = 2;
	const int32 SegClassActor = 3;

	ASceneCapture2D* FindCaptureActor(UWorld* World, const FString& CameraId)
	{
		if (!World)
		{
			return nullptr;
		}

		for (TActorIterator<ASceneCapture2D> It(World); It; ++It)
		{
			if (CameraId.IsEmpty())
			{
				return *It;
			}
#if WITH_EDITOR
			if (It->GetActorLabel() == CameraId)
			{
				return *It;
			}
#endif
			if (It->GetName() == CameraId || It->ActorHasTag(FName(*CameraId)))
			{
				return *It;
			}
		}

		return nullptr;
	}

	ADirectionalLight* FindDirectionalLight(UWorld* World)
	{
		if (!World)
		{
			return nullptr;
		}
		for (TActorIterator<ADirectionalLight> It(World); It; ++It)
		{
			return *It;
		}
		return nullptr;
	}

	ASkyLight* FindSkyLight(UWorld* World)
	{
		if (!World)
		{
			return nullptr;
		}
		for (TActorIterator<ASkyLight> It(World); It; ++It)
		{
			return *It;
		}
		return nullptr;
	}

	AExponentialHeightFog* FindExponentialHeightFog(UWorld* World)
	{
		if (!World)
		{
			return nullptr;
		}
		for (TActorIterator<AExponentialHeightFog> It(World); It; ++It)
		{
			return *It;
		}
		return nullptr;
	}

	ASkyAtmosphere* FindSkyAtmosphere(UWorld* World)
	{
		if (!World)
		{
			return nullptr;
		}
		for (TActorIterator<ASkyAtmosphere> It(World); It; ++It)
		{
			return *It;
		}
		return nullptr;
	}

	bool BuildCapturePngBytes(ASceneCapture2D* CaptureActor, TArray<uint8>& OutPngBytes, int32& OutWidth, int32& OutHeight, FString& OutError)
	{
		if (!CaptureActor)
		{
			OutError = TEXT("camera_not_found");
			return false;
		}

		USceneCaptureComponent2D* CaptureComp = CaptureActor->GetCaptureComponent2D();
		if (!CaptureComp || !CaptureComp->TextureTarget)
		{
			OutError = TEXT("no_render_target");
			return false;
		}

		UTextureRenderTarget2D* RT = CaptureComp->TextureTarget;
		CaptureComp->CaptureScene();
		RT->UpdateResourceImmediate(false);
		FlushRenderingCommands();

		TArray<FColor> Pixels;
		FRenderTarget* RenderTarget = RT->GameThread_GetRenderTargetResource();
		FReadSurfaceDataFlags ReadDataFlags(RCM_UNorm, CubeFace_MAX);
		ReadDataFlags.SetLinearToGamma(true);
		if (!RenderTarget->ReadPixels(Pixels, ReadDataFlags) || Pixels.Num() == 0)
		{
			OutError = TEXT("read_pixels_failed");
			return false;
		}

		// Avoid transparent output appearing blank in image viewers.
		for (FColor& Pixel : Pixels)
		{
			Pixel.A = 255;
		}

		IImageWrapperModule& ImageWrapperModule = FModuleManager::LoadModuleChecked<IImageWrapperModule>(FName("ImageWrapper"));
		TSharedPtr<IImageWrapper> ImageWrapper = ImageWrapperModule.CreateImageWrapper(EImageFormat::PNG);
		if (!ImageWrapper.IsValid())
		{
			OutError = TEXT("png_encoder_unavailable");
			return false;
		}

		ImageWrapper->SetRaw(Pixels.GetData(), Pixels.Num() * sizeof(FColor), RT->SizeX, RT->SizeY, ERGBFormat::BGRA, 8);
		const TArray64<uint8>& PNGData = ImageWrapper->GetCompressed(0);
		OutPngBytes.Reset();
		OutPngBytes.Append(PNGData.GetData(), static_cast<int32>(PNGData.Num()));
		OutWidth = RT->SizeX;
		OutHeight = RT->SizeY;
		return true;
	}

	bool BuildDepthPngBytes16(ASceneCapture2D* CaptureActor, TArray<uint8>& OutPngBytes, int32& OutWidth, int32& OutHeight, FString& OutError, TSharedPtr<FJsonObject> OutDiag = nullptr)
	{
		if (!CaptureActor)
		{
			OutError = TEXT("camera_not_found");
			return false;
		}

		USceneCaptureComponent2D* CaptureComp = CaptureActor->GetCaptureComponent2D();
		if (!CaptureComp || !CaptureComp->TextureTarget)
		{
			OutError = TEXT("no_render_target");
			return false;
		}

		UTextureRenderTarget2D* RT = CaptureComp->TextureTarget;
		if (OutDiag.IsValid())
		{
			OutDiag->SetNumberField(TEXT("rt_format_index"), static_cast<int32>(RT->RenderTargetFormat));
			OutDiag->SetNumberField(TEXT("rt_pixel_format"), static_cast<int32>(RT->GetFormat()));
			OutDiag->SetStringField(TEXT("rt_pixel_format_name"), GetPixelFormatString(RT->GetFormat()));
		}

		const ESceneCaptureSource PreviousSource = CaptureComp->CaptureSource;
		CaptureComp->CaptureSource = ESceneCaptureSource::SCS_SceneDepth;
		CaptureComp->CaptureScene();
		RT->UpdateResourceImmediate(false);
		FlushRenderingCommands();
		CaptureComp->CaptureSource = PreviousSource;

		const int32 Width = RT->SizeX;
		const int32 Height = RT->SizeY;
		FRenderTarget* RenderTarget = RT->GameThread_GetRenderTargetResource();

		// Metal's RHIReadSurfaceData ignores RCM_MinMax for PF_A32B32G32R32F and clamps to UNorm.
		// ReadFloat16Pixels uses a different RHI path (RHIReadSurfaceFloatData) that preserves
		// raw float values, but only works on PF_FloatRGBA (RTF_RGBA16f).
		const EPixelFormat PixelFormat = RT->GetFormat();
		const bool bUseFloat16Path = (PixelFormat == PF_FloatRGBA);
		TArray<FFloat16Color> Float16Pixels;
		TArray<FLinearColor> LinearPixels;
		bool bF16Ok = false;
		bool bLinearOk = false;
		if (bUseFloat16Path)
		{
			bF16Ok = RenderTarget->ReadFloat16Pixels(Float16Pixels) && Float16Pixels.Num() > 0;
		}
		if (!bF16Ok)
		{
			FReadSurfaceDataFlags ReadDataFlags(RCM_MinMax, CubeFace_MAX);
			bLinearOk = RenderTarget->ReadLinearColorPixels(LinearPixels, ReadDataFlags) && LinearPixels.Num() > 0;
		}
		if (!bF16Ok && !bLinearOk)
		{
			OutError = TEXT("read_pixels_failed");
			return false;
		}

		const int32 PixelCount = bF16Ok ? Float16Pixels.Num() : LinearPixels.Num();
		TArray<uint16> Gray16;
		Gray16.SetNumUninitialized(PixelCount);
		float MinR = TNumericLimits<float>::Max();
		float MaxR = -TNumericLimits<float>::Max();
		double SumR = 0.0;
		int32 NonZero = 0;
		for (int32 i = 0; i < PixelCount; ++i)
		{
			const float DepthCm = bF16Ok ? static_cast<float>(Float16Pixels[i].R) : LinearPixels[i].R;
			MinR = FMath::Min(MinR, DepthCm);
			MaxR = FMath::Max(MaxR, DepthCm);
			SumR += DepthCm;
			if (DepthCm > 0.0f) { NonZero++; }
			const int32 Clamped = FMath::Clamp(FMath::RoundToInt(DepthCm), 0, 65535);
			Gray16[i] = static_cast<uint16>(Clamped);
		}

		if (OutDiag.IsValid())
		{
			OutDiag->SetStringField(TEXT("readback_path"), bF16Ok ? TEXT("ReadFloat16Pixels") : TEXT("ReadLinearColorPixels"));
			OutDiag->SetNumberField(TEXT("raw_r_min"), MinR);
			OutDiag->SetNumberField(TEXT("raw_r_max"), MaxR);
			OutDiag->SetNumberField(TEXT("raw_r_mean"), PixelCount > 0 ? SumR / static_cast<double>(PixelCount) : 0.0);
			OutDiag->SetNumberField(TEXT("nonzero_count"), NonZero);
			OutDiag->SetNumberField(TEXT("pixel_count"), PixelCount);
		}

		IImageWrapperModule& ImageWrapperModule = FModuleManager::LoadModuleChecked<IImageWrapperModule>(FName("ImageWrapper"));
		TSharedPtr<IImageWrapper> ImageWrapper = ImageWrapperModule.CreateImageWrapper(EImageFormat::PNG);
		if (!ImageWrapper.IsValid())
		{
			OutError = TEXT("png_encoder_unavailable");
			return false;
		}

		if (!ImageWrapper->SetRaw(
			Gray16.GetData(),
			Gray16.Num() * sizeof(uint16),
			Width,
			Height,
			ERGBFormat::Gray,
			16))
		{
			OutError = TEXT("png_encode_failed");
			return false;
		}

		const TArray64<uint8>& PNGData = ImageWrapper->GetCompressed(0);
		OutPngBytes.Reset();
		OutPngBytes.Append(PNGData.GetData(), static_cast<int32>(PNGData.Num()));
		OutWidth = Width;
		OutHeight = Height;
		return true;
	}

	TArray<TSharedPtr<FJsonValue>> JsonArrayFromVector(const FVector& V)
	{
		TArray<TSharedPtr<FJsonValue>> Arr;
		Arr.Add(MakeShared<FJsonValueNumber>(V.X));
		Arr.Add(MakeShared<FJsonValueNumber>(V.Y));
		Arr.Add(MakeShared<FJsonValueNumber>(V.Z));
		return Arr;
	}

	TArray<TSharedPtr<FJsonValue>> JsonArrayFromRotator(const FRotator& R)
	{
		TArray<TSharedPtr<FJsonValue>> Arr;
		Arr.Add(MakeShared<FJsonValueNumber>(R.Pitch));
		Arr.Add(MakeShared<FJsonValueNumber>(R.Yaw));
		Arr.Add(MakeShared<FJsonValueNumber>(R.Roll));
		return Arr;
	}

	bool ParseVec3FromJson(const TArray<TSharedPtr<FJsonValue>>* Values, FVector& OutVec, FString& OutError)
	{
		if (!Values || Values->Num() != 3)
		{
			OutError = TEXT("requires_xyz");
			return false;
		}
		OutVec.X = static_cast<float>((*Values)[0]->AsNumber());
		OutVec.Y = static_cast<float>((*Values)[1]->AsNumber());
		OutVec.Z = static_cast<float>((*Values)[2]->AsNumber());
		return true;
	}

	bool ParseRot3FromJson(const TArray<TSharedPtr<FJsonValue>>* Values, FRotator& OutRot, FString& OutError)
	{
		if (!Values || Values->Num() != 3)
		{
			OutError = TEXT("requires_pitch_yaw_roll");
			return false;
		}
		OutRot.Pitch = static_cast<float>((*Values)[0]->AsNumber());
		OutRot.Yaw = static_cast<float>((*Values)[1]->AsNumber());
		OutRot.Roll = static_cast<float>((*Values)[2]->AsNumber());
		return true;
	}

	ECollisionChannel TraceChannelFromString(const FString& ChannelName)
	{
		if (ChannelName.Equals(TEXT("WorldDynamic"), ESearchCase::IgnoreCase))
		{
			return ECC_WorldDynamic;
		}
		if (ChannelName.Equals(TEXT("Pawn"), ESearchCase::IgnoreCase))
		{
			return ECC_Pawn;
		}
		if (ChannelName.Equals(TEXT("Visibility"), ESearchCase::IgnoreCase))
		{
			return ECC_Visibility;
		}
		return ECC_WorldStatic;
	}

	bool TryGroundTraceAtCandidate(UWorld* World, const FVector& Candidate, float TraceExtent, FVector& OutGroundPoint)
	{
		if (!World)
		{
			return false;
		}
		FCollisionQueryParams TraceParams(SCENE_QUERY_STAT(BridgeGroundTrace), false);
		const FVector TraceStart(Candidate.X, Candidate.Y, Candidate.Z + TraceExtent);
		const FVector TraceEnd(Candidate.X, Candidate.Y, Candidate.Z - TraceExtent);
		FHitResult Hit;
		if (World->LineTraceSingleByChannel(Hit, TraceStart, TraceEnd, ECC_WorldStatic, TraceParams))
		{
			OutGroundPoint = Hit.ImpactPoint;
			return true;
		}
		return false;
	}

	FString CaptureSourceToString(ESceneCaptureSource CaptureSource)
	{
		switch (CaptureSource)
		{
		case ESceneCaptureSource::SCS_SceneColorHDR:
			return TEXT("SCS_SceneColorHDR");
		case ESceneCaptureSource::SCS_SceneColorHDRNoAlpha:
			return TEXT("SCS_SceneColorHDRNoAlpha");
		case ESceneCaptureSource::SCS_FinalColorLDR:
			return TEXT("SCS_FinalColorLDR");
		case ESceneCaptureSource::SCS_SceneColorSceneDepth:
			return TEXT("SCS_SceneColorSceneDepth");
		case ESceneCaptureSource::SCS_SceneDepth:
			return TEXT("SCS_SceneDepth");
		case ESceneCaptureSource::SCS_DeviceDepth:
			return TEXT("SCS_DeviceDepth");
		case ESceneCaptureSource::SCS_Normal:
			return TEXT("SCS_Normal");
		case ESceneCaptureSource::SCS_BaseColor:
			return TEXT("SCS_BaseColor");
		case ESceneCaptureSource::SCS_FinalColorHDR:
			return TEXT("SCS_FinalColorHDR");
		case ESceneCaptureSource::SCS_FinalToneCurveHDR:
			return TEXT("SCS_FinalToneCurveHDR");
		case ESceneCaptureSource::SCS_MAX:
			return TEXT("SCS_MAX");
		default:
			return TEXT("Unknown");
		}
	}

	bool TrySetMovementStateByName(ACharacter* Character, const FString& StateName, FString& OutError)
	{
		if (!Character)
		{
			OutError = TEXT("character_not_found");
			return false;
		}

		auto FindMovementStateProperty = [](UObject* ContainerObject, FProperty*& OutProp, UEnum*& OutEnum) -> bool
		{
			if (!ContainerObject)
			{
				return false;
			}

			for (TFieldIterator<FProperty> It(ContainerObject->GetClass()); It; ++It)
			{
				FProperty* Prop = *It;
				if (!Prop)
				{
					continue;
				}

				const FString PropName = Prop->GetName();
				if (!PropName.Contains(TEXT("MovementState"), ESearchCase::IgnoreCase) &&
					!PropName.Contains(TEXT("EMovementState"), ESearchCase::IgnoreCase))
				{
					continue;
				}

				if (FEnumProperty* EnumProp = CastField<FEnumProperty>(Prop))
				{
					OutProp = EnumProp;
					OutEnum = EnumProp->GetEnum();
					return OutEnum != nullptr;
				}

				if (FByteProperty* ByteProp = CastField<FByteProperty>(Prop))
				{
					OutProp = ByteProp;
					OutEnum = ByteProp->Enum;
					return OutEnum != nullptr;
				}
			}

			return false;
		};

		USkeletalMeshComponent* Mesh = Character->GetMesh();
		if (!Mesh)
		{
			OutError = TEXT("character_has_no_mesh");
			return false;
		}

		UObject* TargetObject = nullptr;
		FProperty* TargetProp = nullptr;
		UEnum* Enum = nullptr;
		if (UAnimInstance* AnimInst = Mesh->GetAnimInstance())
		{
			if (FindMovementStateProperty(AnimInst, TargetProp, Enum))
			{
				TargetObject = AnimInst;
			}
		}
		if (!TargetObject && FindMovementStateProperty(Character, TargetProp, Enum))
		{
			TargetObject = Character;
		}
		if (!TargetObject || !TargetProp || !Enum)
		{
			OutError = TEXT("movement_state_enum_not_found");
			return false;
		}

		int64 EnumValue = INDEX_NONE;
		const FString Candidate = StateName.TrimStartAndEnd();
		for (int32 i = 0; i < Enum->NumEnums(); ++i)
		{
			const FString NameString = Enum->GetNameStringByIndex(i);
			const FString DisplayString = Enum->GetDisplayNameTextByIndex(i).ToString();
			if (NameString.Equals(Candidate, ESearchCase::IgnoreCase) ||
				DisplayString.Equals(Candidate, ESearchCase::IgnoreCase))
			{
				EnumValue = Enum->GetValueByIndex(i);
				break;
			}
		}

		if (EnumValue == INDEX_NONE)
		{
			OutError = FString::Printf(TEXT("invalid_movement_state:%s"), *StateName);
			return false;
		}

		void* ValuePtr = TargetProp->ContainerPtrToValuePtr<void>(TargetObject);
		if (FEnumProperty* EnumProp = CastField<FEnumProperty>(TargetProp))
		{
			EnumProp->GetUnderlyingProperty()->SetIntPropertyValue(ValuePtr, EnumValue);
		}
		else if (FByteProperty* ByteProp = CastField<FByteProperty>(TargetProp))
		{
			ByteProp->SetPropertyValue(ValuePtr, static_cast<uint8>(EnumValue));
		}

		return true;
	}

	bool TryGetMovementStateName(ACharacter* Character, FString& OutStateName, FString& OutError)
	{
		if (!Character)
		{
			OutError = TEXT("character_not_found");
			return false;
		}

		auto FindMovementStateProperty = [](UObject* ContainerObject, FProperty*& OutProp, UEnum*& OutEnum) -> bool
		{
			if (!ContainerObject)
			{
				return false;
			}

			for (TFieldIterator<FProperty> It(ContainerObject->GetClass()); It; ++It)
			{
				FProperty* Prop = *It;
				if (!Prop)
				{
					continue;
				}

				const FString PropName = Prop->GetName();
				if (!PropName.Contains(TEXT("MovementState"), ESearchCase::IgnoreCase) &&
					!PropName.Contains(TEXT("EMovementState"), ESearchCase::IgnoreCase))
				{
					continue;
				}

				if (FEnumProperty* EnumProp = CastField<FEnumProperty>(Prop))
				{
					OutProp = EnumProp;
					OutEnum = EnumProp->GetEnum();
					return OutEnum != nullptr;
				}

				if (FByteProperty* ByteProp = CastField<FByteProperty>(Prop))
				{
					OutProp = ByteProp;
					OutEnum = ByteProp->Enum;
					return OutEnum != nullptr;
				}
			}

			return false;
		};

		USkeletalMeshComponent* Mesh = Character->GetMesh();
		if (!Mesh)
		{
			OutError = TEXT("character_has_no_mesh");
			return false;
		}

		UObject* TargetObject = nullptr;
		FProperty* TargetProp = nullptr;
		UEnum* Enum = nullptr;
		if (UAnimInstance* AnimInst = Mesh->GetAnimInstance())
		{
			if (FindMovementStateProperty(AnimInst, TargetProp, Enum))
			{
				TargetObject = AnimInst;
			}
		}
		if (!TargetObject && FindMovementStateProperty(Character, TargetProp, Enum))
		{
			TargetObject = Character;
		}
		if (!TargetObject || !TargetProp || !Enum)
		{
			OutError = TEXT("movement_state_enum_not_found");
			return false;
		}

		void* ValuePtr = TargetProp->ContainerPtrToValuePtr<void>(TargetObject);
		int64 EnumValue = INDEX_NONE;
		if (FEnumProperty* EnumProp = CastField<FEnumProperty>(TargetProp))
		{
			EnumValue = EnumProp->GetUnderlyingProperty()->GetSignedIntPropertyValue(ValuePtr);
		}
		else if (FByteProperty* ByteProp = CastField<FByteProperty>(TargetProp))
		{
			EnumValue = ByteProp->GetPropertyValue(ValuePtr);
		}
		else
		{
			OutError = TEXT("movement_state_property_not_enum");
			return false;
		}

		const int32 EnumIndex = Enum->GetIndexByValue(EnumValue);
		if (EnumIndex == INDEX_NONE)
		{
			OutError = FString::Printf(TEXT("movement_state_value_not_found:%lld"), EnumValue);
			return false;
		}

		OutStateName = Enum->GetNameStringByIndex(EnumIndex);
		return !OutStateName.IsEmpty();
	}
}

void UUEBridgeEngineSubsystem::Initialize(FSubsystemCollectionBase& Collection)
{
	Super::Initialize(Collection);

	ISocketSubsystem* SocketSubsystem = ISocketSubsystem::Get(PLATFORM_SOCKETSUBSYSTEM);
	if (!SocketSubsystem)
	{
		UE_LOG(LogTemp, Error, TEXT("UE_Bridge: no socket subsystem"));
		return;
	}

	const int32 Port = FMath::Clamp(CVarUEBridgePort.GetValueOnGameThread(), 1, 65535);

	ListenSocket = SocketSubsystem->CreateSocket(NAME_Stream, TEXT("UEBridgeListen"), false);
	if (!ListenSocket)
	{
		UE_LOG(LogTemp, Error, TEXT("UE_Bridge: failed to create listen socket"));
		return;
	}

	ListenSocket->SetReuseAddr(true);

	const FIPv4Endpoint Endpoint(FIPv4Address::Any, Port);
	TSharedRef<FInternetAddr> Addr = Endpoint.ToInternetAddr();

	if (!ListenSocket->Bind(*Addr))
	{
		UE_LOG(LogTemp, Error, TEXT("UE_Bridge: bind failed on port %d"), Port);
		SocketSubsystem->DestroySocket(ListenSocket);
		ListenSocket = nullptr;
		return;
	}

	if (!ListenSocket->Listen(8))
	{
		UE_LOG(LogTemp, Error, TEXT("UE_Bridge: listen failed on port %d"), Port);
		SocketSubsystem->DestroySocket(ListenSocket);
		ListenSocket = nullptr;
		return;
	}

	ListenSocket->SetNonBlocking(true);
	bTickEnabled = true;

	WorldInitHandle = FWorldDelegates::OnPostWorldInitialization.AddUObject(this, &UUEBridgeEngineSubsystem::HandlePostWorldInitialization);
	WorldCleanupHandle = FWorldDelegates::OnWorldCleanup.AddUObject(this, &UUEBridgeEngineSubsystem::HandleWorldCleanup);

	UE_LOG(LogTemp, Log, TEXT("UE_Bridge v%s: listening on 0.0.0.0:%d (Python: connect and send NDJSON)"), BridgeVersion, Port);
}

void UUEBridgeEngineSubsystem::Deinitialize()
{
	if (WorldInitHandle.IsValid())
	{
		FWorldDelegates::OnPostWorldInitialization.Remove(WorldInitHandle);
		WorldInitHandle.Reset();
	}

	if (WorldCleanupHandle.IsValid())
	{
		FWorldDelegates::OnWorldCleanup.Remove(WorldCleanupHandle);
		WorldCleanupHandle.Reset();
	}

	for (TPair<FObjectKey, FDelegateHandle>& Pair : WorldBeginPlayHandles)
	{
		if (UWorld* World = Cast<UWorld>(Pair.Key.ResolveObjectPtr()))
		{
			World->OnWorldBeginPlay.Remove(Pair.Value);
		}
	}
	WorldBeginPlayHandles.Reset();

	StopServer();
	SpawnedCharacters.Reset();
	CharacterStencilIds.Reset();
	SceneStencilIds.Reset();
	bTickEnabled = false;
	Super::Deinitialize();
}

void UUEBridgeEngineSubsystem::StopServer()
{
	ISocketSubsystem* SocketSubsystem = ISocketSubsystem::Get(PLATFORM_SOCKETSUBSYSTEM);
	if (!SocketSubsystem)
	{
		Clients.Reset();
		ListenSocket = nullptr;
		return;
	}

	for (TUniquePtr<FClientState>& Client : Clients)
	{
		if (Client && Client->Socket)
		{
			Client->Socket->Close();
			SocketSubsystem->DestroySocket(Client->Socket);
			Client->Socket = nullptr;
		}
	}
	Clients.Reset();

	if (ListenSocket)
	{
		ListenSocket->Close();
		SocketSubsystem->DestroySocket(ListenSocket);
		ListenSocket = nullptr;
	}
}

void UUEBridgeEngineSubsystem::Tick(float DeltaTime)
{
	PollListen();
	PollClients();
}

TStatId UUEBridgeEngineSubsystem::GetStatId() const
{
	RETURN_QUICK_DECLARE_CYCLE_STAT(UUEBridgeEngineSubsystem, STATGROUP_Tickables);
}

void UUEBridgeEngineSubsystem::HandlePostWorldInitialization(UWorld* World, const UWorld::InitializationValues IVS)
{
	if (!IsSupportedGameWorld(World))
	{
		return;
	}

	const FObjectKey WorldKey(World);
	if (WorldBeginPlayHandles.Contains(WorldKey))
	{
		return;
	}

	const FDelegateHandle Handle = World->OnWorldBeginPlay.AddWeakLambda(this, [this, WeakWorld = TWeakObjectPtr<UWorld>(World)]()
	{
		if (UWorld* ResolvedWorld = WeakWorld.Get())
		{
			HandleWorldBeginPlay(*ResolvedWorld);
		}
	});

	WorldBeginPlayHandles.Add(WorldKey, Handle);
}

void UUEBridgeEngineSubsystem::HandleWorldCleanup(UWorld* World, bool bSessionEnded, bool bCleanupResources)
{
	if (!World)
	{
		return;
	}

	const FObjectKey WorldKey(World);
	if (FDelegateHandle* Handle = WorldBeginPlayHandles.Find(WorldKey))
	{
		World->OnWorldBeginPlay.Remove(*Handle);
		WorldBeginPlayHandles.Remove(WorldKey);
	}

	CleanupStaleCharacterEntries();
}

void UUEBridgeEngineSubsystem::HandleWorldBeginPlay(UWorld& World)
{
	// A new PIE session has started. Any characters or stencil bindings from a
	// previous session refer to actors in a now-destroyed world — leaving them
	// in place causes the next character spawn to be handed a stale id that the
	// new session's scene actors may already have claimed (id collision in the
	// seg mask). Reset character state and the id cursor before re-binding
	// scene stencils so every spawn gets a guaranteed-fresh, unique id.
	SpawnedCharacters.Reset();
	CharacterStencilIds.Reset();
	NextStencilId = 1;
	AssignSceneStencilIds(&World);
}

void UUEBridgeEngineSubsystem::PollListen()
{
	if (!ListenSocket)
	{
		return;
	}

	bool bHasPending = false;
	if (!ListenSocket->HasPendingConnection(bHasPending) || !bHasPending)
	{
		return;
	}

	ISocketSubsystem* SocketSubsystem = ISocketSubsystem::Get(PLATFORM_SOCKETSUBSYSTEM);
	FSocket* ClientSocket = ListenSocket->Accept(TEXT("UEBridgeClient"));
	if (!ClientSocket)
	{
		return;
	}

	ClientSocket->SetNonBlocking(true);

	TUniquePtr<FClientState> Client = MakeUnique<FClientState>();
	Client->Socket = ClientSocket;
	Clients.Add(MoveTemp(Client));

	UE_LOG(LogTemp, Log, TEXT("UE_Bridge: client connected"));
}

void UUEBridgeEngineSubsystem::PollClients()
{
	ISocketSubsystem* SocketSubsystem = ISocketSubsystem::Get(PLATFORM_SOCKETSUBSYSTEM);
	if (!SocketSubsystem)
	{
		return;
	}

	for (int32 i = Clients.Num() - 1; i >= 0; --i)
	{
		FClientState* Client = Clients[i].Get();
		if (!Client || !Client->Socket)
		{
			Clients.RemoveAtSwap(i);
			continue;
		}

		ESocketConnectionState ConnState = Client->Socket->GetConnectionState();
		if (ConnState == SCS_ConnectionError)
		{
			Client->Socket->Close();
			SocketSubsystem->DestroySocket(Client->Socket);
			Client->Socket = nullptr;
			Clients.RemoveAtSwap(i);
			continue;
		}

		uint32 Pending = 0;
		while (Client->Socket->HasPendingData(Pending) && Pending > 0)
		{
			TArray<uint8> Chunk;
			Chunk.SetNumUninitialized(static_cast<int32>(Pending));
			int32 Read = 0;
			if (!Client->Socket->Recv(Chunk.GetData(), Chunk.Num(), Read) || Read <= 0)
			{
				break;
			}
			Chunk.SetNum(Read);
			Client->RecvBuffer.Append(Chunk);
		}

		while (Client->RecvBuffer.Num() > 0)
		{
			int32 LineEnd = INDEX_NONE;
			for (int32 b = 0; b < Client->RecvBuffer.Num(); ++b)
			{
				if (Client->RecvBuffer[b] == '\n')
				{
					LineEnd = b;
					break;
				}
			}

			if (LineEnd == INDEX_NONE)
			{
				break;
			}

			const int32 LineLen = LineEnd;
			FUTF8ToTCHAR Convert(reinterpret_cast<const ANSICHAR*>(Client->RecvBuffer.GetData()), LineLen);
			const FString Line(Convert.Length(), Convert.Get());

			Client->RecvBuffer.RemoveAt(0, LineEnd + 1, EAllowShrinking::No);

			ProcessLine(*Client, Line);
		}
	}
}

void UUEBridgeEngineSubsystem::ProcessLine(FClientState& Client, FStringView Line)
{
	FString Trimmed(Line);
	Trimmed.TrimStartAndEndInline();
	if (Trimmed.IsEmpty())
	{
		return;
	}

	TSharedPtr<FJsonObject> Request;
	const TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(Trimmed);
	if (!FJsonSerializer::Deserialize(Reader, Request) || !Request.IsValid())
	{
		TSharedPtr<FJsonObject> Err = MakeShared<FJsonObject>();
		Err->SetBoolField(TEXT("ok"), false);
		Err->SetStringField(TEXT("error"), TEXT("invalid_json"));
		SendJsonLine(Client.Socket, Err);
		return;
	}

	double IdNumber = 0.0;
	Request->TryGetNumberField(TEXT("id"), IdNumber);
	const int32 Id = static_cast<int32>(IdNumber);

	FString Cmd;
	if (!Request->TryGetStringField(TEXT("cmd"), Cmd))
	{
		TSharedPtr<FJsonObject> Err = MakeShared<FJsonObject>();
		Err->SetBoolField(TEXT("ok"), false);
		Err->SetNumberField(TEXT("id"), Id);
		Err->SetStringField(TEXT("error"), TEXT("missing_cmd"));
		SendJsonLine(Client.Socket, Err);
		return;
	}

	TSharedPtr<FJsonObject> Reply = MakeShared<FJsonObject>();
	Reply->SetNumberField(TEXT("id"), Id);

	if (Cmd == TEXT("ping"))
	{
		Reply->SetBoolField(TEXT("ok"), true);
		Reply->SetStringField(TEXT("result"), TEXT("pong"));
		Reply->SetStringField(TEXT("bridge_version"), BridgeVersion);
	}
	else if (Cmd == TEXT("get_bridge_version"))
	{
		Reply->SetBoolField(TEXT("ok"), true);
		Reply->SetStringField(TEXT("bridge_version"), BridgeVersion);
	}
	else if (Cmd == TEXT("echo"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		if (Request->TryGetObjectField(TEXT("args"), ArgsPtr) && ArgsPtr && ArgsPtr->IsValid())
		{
			FString Text;
			if ((*ArgsPtr)->TryGetStringField(TEXT("text"), Text))
			{
				Reply->SetBoolField(TEXT("ok"), true);
				Reply->SetStringField(TEXT("result"), Text);
			}
			else
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("echo_requires_args.text"));
			}
		}
		else
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("echo_requires_args"));
		}
	}
	else if (Cmd == TEXT("spawn_character"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		if (!Request->TryGetObjectField(TEXT("args"), ArgsPtr) || !ArgsPtr || !ArgsPtr->IsValid())
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("spawn_character_requires_args"));
		}
		else
		{
			FString CharacterId;
			const TArray<TSharedPtr<FJsonValue>>* LocationValues = nullptr;
			if (!(*ArgsPtr)->TryGetStringField(TEXT("character_id"), CharacterId))
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("spawn_character_requires_args.character_id"));
			}
			else if (!(*ArgsPtr)->TryGetArrayField(TEXT("location"), LocationValues) || !LocationValues || LocationValues->Num() != 3)
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("spawn_character_requires_args.location_xyz"));
			}
			else
			{
				const TArray<TSharedPtr<FJsonValue>>& LocationArray = *LocationValues;
				const FVector Location(
					static_cast<float>(LocationArray[0]->AsNumber()),
					static_cast<float>(LocationArray[1]->AsNumber()),
					static_cast<float>(LocationArray[2]->AsNumber()));

				FString BlueprintPath;
				FString MeshPath;
				(*ArgsPtr)->TryGetStringField(TEXT("blueprint"), BlueprintPath);
				(*ArgsPtr)->TryGetStringField(TEXT("mesh"), MeshPath);
				double YawDegrees = 0.0;
				(*ArgsPtr)->TryGetNumberField(TEXT("yaw"), YawDegrees);
				double UniformScale = 1.0;
				(*ArgsPtr)->TryGetNumberField(TEXT("scale"), UniformScale);

				if (UWorld* World = GetActivePlayWorld())
				{
					FString Error;
					if (ACharacter* SpawnedCharacter = SpawnCharacterWithId(
						World,
						CharacterId,
						Location,
						BlueprintPath,
						MeshPath,
						static_cast<float>(YawDegrees),
						static_cast<float>(UniformScale),
						Error))
					{
						Reply->SetBoolField(TEXT("ok"), true);
						Reply->SetStringField(TEXT("character_id"), CharacterId);
						Reply->SetStringField(TEXT("world"), World->GetName());
						Reply->SetStringField(TEXT("actor_name"), SpawnedCharacter->GetName());
						if (!BlueprintPath.IsEmpty())
						{
							Reply->SetStringField(TEXT("blueprint"), BlueprintPath);
						}
						if (!MeshPath.IsEmpty())
						{
							Reply->SetStringField(TEXT("mesh"), MeshPath);
						}
						Reply->SetNumberField(TEXT("yaw"), SpawnedCharacter->GetActorRotation().Yaw);
						Reply->SetNumberField(TEXT("scale"), SpawnedCharacter->GetActorScale3D().X);
						if (const int32* StencilId = CharacterStencilIds.Find(CharacterId))
						{
							Reply->SetNumberField(TEXT("stencil_id"), *StencilId);
						}

						// Movement/placement diagnostics so we can tell apart a real
						// gravity bug (capsule not falling) from a mesh-offset bug
						// (capsule grounded but skeletal mesh hovering above it).
						TSharedPtr<FJsonObject> Diag = MakeShared<FJsonObject>();
						if (UCapsuleComponent* Capsule = SpawnedCharacter->GetCapsuleComponent())
						{
							Diag->SetNumberField(TEXT("capsule_half_height"), Capsule->GetScaledCapsuleHalfHeight());
							Diag->SetNumberField(TEXT("capsule_world_z"), Capsule->GetComponentLocation().Z);
							Diag->SetStringField(TEXT("capsule_collision_enabled"),
								UEnum::GetValueAsString(Capsule->GetCollisionEnabled()));
						}
						if (USkeletalMeshComponent* MeshComp = SpawnedCharacter->GetMesh())
						{
							Diag->SetNumberField(TEXT("mesh_relative_z"), MeshComp->GetRelativeLocation().Z);
							Diag->SetNumberField(TEXT("mesh_world_z"), MeshComp->GetComponentLocation().Z);
							Diag->SetBoolField(TEXT("mesh_simulating_physics"), MeshComp->IsSimulatingPhysics());
							const FRotator MeshRot = MeshComp->GetRelativeRotation();
							Diag->SetNumberField(TEXT("mesh_relative_yaw"), MeshRot.Yaw);
							// Report full 3-axis scale so a non-uniform stretch (e.g. tall/skinny
							// "Slenderman" look) is visible instead of being hidden behind a single
							// X component that reads ~1.0.
							const FVector MeshRelScale = MeshComp->GetRelativeScale3D();
							const FVector MeshWorldScale = MeshComp->GetComponentScale();
							Diag->SetNumberField(TEXT("mesh_relative_scale"), MeshRelScale.X);
							Diag->SetNumberField(TEXT("mesh_world_scale"), MeshWorldScale.X);
							Diag->SetStringField(TEXT("mesh_relative_scale_xyz"),
								FString::Printf(TEXT("%.4f,%.4f,%.4f"), MeshRelScale.X, MeshRelScale.Y, MeshRelScale.Z));
							Diag->SetStringField(TEXT("mesh_world_scale_xyz"),
								FString::Printf(TEXT("%.4f,%.4f,%.4f"), MeshWorldScale.X, MeshWorldScale.Y, MeshWorldScale.Z));
						}
						const FVector ActorScale = SpawnedCharacter->GetActorScale3D();
						Diag->SetNumberField(TEXT("actor_scale"), ActorScale.X);
						Diag->SetStringField(TEXT("actor_scale_xyz"),
							FString::Printf(TEXT("%.4f,%.4f,%.4f"), ActorScale.X, ActorScale.Y, ActorScale.Z));
						if (UCharacterMovementComponent* MoveComp = SpawnedCharacter->GetCharacterMovement())
						{
							Diag->SetNumberField(TEXT("movement_mode"), static_cast<int32>(MoveComp->MovementMode.GetValue()));
							Diag->SetNumberField(TEXT("gravity_scale"), MoveComp->GravityScale);
							Diag->SetBoolField(TEXT("is_falling"), MoveComp->IsFalling());
							Diag->SetBoolField(TEXT("movement_tick_enabled"), MoveComp->IsComponentTickEnabled());
							Diag->SetBoolField(TEXT("orient_rotation_to_movement"), MoveComp->bOrientRotationToMovement);
							Diag->SetBoolField(TEXT("use_controller_yaw"), SpawnedCharacter->bUseControllerRotationYaw);
						}
						Reply->SetObjectField(TEXT("movement_diag"), Diag);
					}
					else
					{
						Reply->SetBoolField(TEXT("ok"), false);
						Reply->SetStringField(TEXT("error"), Error);
					}
				}
				else
				{
					Reply->SetBoolField(TEXT("ok"), false);
					Reply->SetStringField(TEXT("error"), TEXT("no_play_world"));
				}
			}
		}
	}
	else if (Cmd == TEXT("move_character"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		if (!Request->TryGetObjectField(TEXT("args"), ArgsPtr) || !ArgsPtr || !ArgsPtr->IsValid())
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("move_character_requires_args"));
		}
		else
		{
			FString CharacterId;
			const TArray<TSharedPtr<FJsonValue>>* LocationValues = nullptr;
			if (!(*ArgsPtr)->TryGetStringField(TEXT("character_id"), CharacterId))
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("move_character_requires_args.character_id"));
			}
			else if (!(*ArgsPtr)->TryGetArrayField(TEXT("location"), LocationValues) || !LocationValues || LocationValues->Num() != 3)
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("move_character_requires_args.location_xyz"));
			}
			else
			{
				ACharacter* Character = FindCharacterById(CharacterId);
				if (!Character)
				{
					Reply->SetBoolField(TEXT("ok"), false);
					Reply->SetStringField(TEXT("error"), FString::Printf(TEXT("character_not_found:%s"), *CharacterId));
				}
				else if (!Character->GetController())
				{
					Reply->SetBoolField(TEXT("ok"), false);
					Reply->SetStringField(TEXT("error"), TEXT("character_has_no_controller"));
				}
				else if (AAIController* AIController = Cast<AAIController>(Character->GetController()))
				{
					const TArray<TSharedPtr<FJsonValue>>& LocationArray = *LocationValues;
					const FVector Destination(
						static_cast<float>(LocationArray[0]->AsNumber()),
						static_cast<float>(LocationArray[1]->AsNumber()),
						static_cast<float>(LocationArray[2]->AsNumber()));

					const float AcceptanceRadius = 75.f;
					auto TryMove =
						[AIController, &Destination, AcceptanceRadius](bool bUsePathfinding, bool bProjectDestinationToNavigation)
					{
						return AIController->MoveToLocation(
							Destination,
							AcceptanceRadius,
							true, // bStopOnOverlap
							bUsePathfinding,
							bProjectDestinationToNavigation,
							true, // bCanStrafe
							nullptr,
							true); // bAllowPartialPath
					};

					EPathFollowingRequestResult::Type MoveResult = TryMove(true, true);
					if (MoveResult != EPathFollowingRequestResult::RequestSuccessful
						&& MoveResult != EPathFollowingRequestResult::AlreadyAtGoal)
					{
						MoveResult = TryMove(false, false);
					}

					if (MoveResult == EPathFollowingRequestResult::RequestSuccessful
						|| MoveResult == EPathFollowingRequestResult::AlreadyAtGoal)
					{
						Reply->SetBoolField(TEXT("ok"), true);
						Reply->SetStringField(TEXT("character_id"), CharacterId);
					}
					else
					{
						Reply->SetBoolField(TEXT("ok"), false);
						Reply->SetStringField(TEXT("error"), FString::Printf(TEXT("move_to_failed:%d"), static_cast<int32>(MoveResult)));
					}
				}
				else
				{
					Reply->SetBoolField(TEXT("ok"), false);
					Reply->SetStringField(TEXT("error"), TEXT("controller_not_ai"));
				}
			}
		}
	}
	else if (Cmd == TEXT("set_character_movement_state"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		if (!Request->TryGetObjectField(TEXT("args"), ArgsPtr) || !ArgsPtr || !ArgsPtr->IsValid())
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("set_character_movement_state_requires_args"));
		}
		else
		{
			FString CharacterId;
			FString MovementState;
			if (!(*ArgsPtr)->TryGetStringField(TEXT("character_id"), CharacterId))
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("set_character_movement_state_requires_args.character_id"));
			}
			else if (!(*ArgsPtr)->TryGetStringField(TEXT("movement_state"), MovementState))
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("set_character_movement_state_requires_args.movement_state"));
			}
			else if (ACharacter* Character = FindCharacterById(CharacterId))
			{
				FString Error;
				if (TrySetMovementStateByName(Character, MovementState, Error))
				{
					Reply->SetBoolField(TEXT("ok"), true);
					Reply->SetStringField(TEXT("character_id"), CharacterId);
					Reply->SetStringField(TEXT("movement_state"), MovementState);
				}
				else
				{
					Reply->SetBoolField(TEXT("ok"), false);
					Reply->SetStringField(TEXT("error"), Error);
				}
			}
			else
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), FString::Printf(TEXT("character_not_found:%s"), *CharacterId));
			}
		}
	}
	else if (Cmd == TEXT("get_character_movement_state"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		if (!Request->TryGetObjectField(TEXT("args"), ArgsPtr) || !ArgsPtr || !ArgsPtr->IsValid())
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("get_character_movement_state_requires_args"));
		}
		else
		{
			FString CharacterId;
			if (!(*ArgsPtr)->TryGetStringField(TEXT("character_id"), CharacterId))
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("get_character_movement_state_requires_args.character_id"));
			}
			else if (ACharacter* Character = FindCharacterById(CharacterId))
			{
				FString MovementState;
				FString Error;
				if (TryGetMovementStateName(Character, MovementState, Error))
				{
					Reply->SetBoolField(TEXT("ok"), true);
					Reply->SetStringField(TEXT("character_id"), CharacterId);
					Reply->SetStringField(TEXT("movement_state"), MovementState);
				}
				else
				{
					Reply->SetBoolField(TEXT("ok"), false);
					Reply->SetStringField(TEXT("error"), Error);
				}
			}
			else
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), FString::Printf(TEXT("character_not_found:%s"), *CharacterId));
			}
		}
	}
	else if (Cmd == TEXT("get_character_location"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		if (!Request->TryGetObjectField(TEXT("args"), ArgsPtr) || !ArgsPtr || !ArgsPtr->IsValid())
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("get_character_location_requires_args"));
		}
		else
		{
			FString CharacterId;
			if (!(*ArgsPtr)->TryGetStringField(TEXT("character_id"), CharacterId))
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("get_character_location_requires_args.character_id"));
			}
			else if (ACharacter* Character = FindCharacterById(CharacterId))
			{
				const FVector Loc = Character->GetActorLocation();
				Reply->SetBoolField(TEXT("ok"), true);
				Reply->SetStringField(TEXT("character_id"), CharacterId);
				Reply->SetArrayField(TEXT("location"), JsonArrayFromVector(Loc));
			}
			else
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), FString::Printf(TEXT("character_not_found:%s"), *CharacterId));
			}
		}
	}
	else if (Cmd == TEXT("destroy_character"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		if (!Request->TryGetObjectField(TEXT("args"), ArgsPtr) || !ArgsPtr || !ArgsPtr->IsValid())
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("destroy_character_requires_args"));
		}
		else
		{
			FString CharacterId;
			if (!(*ArgsPtr)->TryGetStringField(TEXT("character_id"), CharacterId))
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("destroy_character_requires_args.character_id"));
			}
			else if (ACharacter* Character = FindCharacterById(CharacterId))
			{
				if (AController* Ctrl = Character->GetController())
				{
					Ctrl->Destroy();
				}
				Character->Destroy();
				SpawnedCharacters.Remove(CharacterId);
				CharacterStencilIds.Remove(CharacterId);
				Reply->SetBoolField(TEXT("ok"), true);
				Reply->SetStringField(TEXT("character_id"), CharacterId);
			}
			else
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), FString::Printf(TEXT("character_not_found:%s"), *CharacterId));
			}
		}
	}
	else if (Cmd == TEXT("list_characters"))
	{
		CleanupStaleCharacterEntries();
		TArray<TSharedPtr<FJsonValue>> Out;
		for (const TPair<FString, TWeakObjectPtr<ACharacter>>& Pair : SpawnedCharacters)
		{
			ACharacter* C = Pair.Value.Get();
			if (!C)
			{
				continue;
			}
			TSharedPtr<FJsonObject> Entry = MakeShared<FJsonObject>();
			Entry->SetStringField(TEXT("character_id"), Pair.Key);
			Entry->SetArrayField(TEXT("location"), JsonArrayFromVector(C->GetActorLocation()));
			FString State;
			FString Err;
			if (TryGetMovementStateName(C, State, Err))
			{
				Entry->SetStringField(TEXT("movement_state"), State);
			}
			if (const int32* StencilId = CharacterStencilIds.Find(Pair.Key))
			{
				Entry->SetNumberField(TEXT("stencil_id"), *StencilId);
			}
			Out.Add(MakeShared<FJsonValueObject>(Entry));
		}
		Reply->SetBoolField(TEXT("ok"), true);
		Reply->SetArrayField(TEXT("characters"), Out);
	}
	else if (Cmd == TEXT("set_character_location"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		if (!Request->TryGetObjectField(TEXT("args"), ArgsPtr) || !ArgsPtr || !ArgsPtr->IsValid())
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("set_character_location_requires_args"));
		}
		else
		{
			FString CharacterId;
			const TArray<TSharedPtr<FJsonValue>>* LocationValues = nullptr;
			const TArray<TSharedPtr<FJsonValue>>* RotationValues = nullptr;
			if (!(*ArgsPtr)->TryGetStringField(TEXT("character_id"), CharacterId))
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("set_character_location_requires_args.character_id"));
			}
			else if (!(*ArgsPtr)->TryGetArrayField(TEXT("location"), LocationValues))
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("set_character_location_requires_args.location_xyz"));
			}
			else if (ACharacter* Character = FindCharacterById(CharacterId))
			{
				FVector NewLocation;
				FString ParseError;
				if (!ParseVec3FromJson(LocationValues, NewLocation, ParseError))
				{
					Reply->SetBoolField(TEXT("ok"), false);
					Reply->SetStringField(TEXT("error"), FString::Printf(TEXT("set_character_location_%s"), *ParseError));
				}
				else
				{
					FRotator NewRotation = Character->GetActorRotation();
					bool bRotationOk = true;
					if ((*ArgsPtr)->TryGetArrayField(TEXT("rotation"), RotationValues) && RotationValues)
					{
						bRotationOk = ParseRot3FromJson(RotationValues, NewRotation, ParseError);
					}
					if (!bRotationOk)
					{
						Reply->SetBoolField(TEXT("ok"), false);
						Reply->SetStringField(TEXT("error"), FString::Printf(TEXT("set_character_location_%s"), *ParseError));
					}
					else
					{
						Character->TeleportTo(NewLocation, NewRotation, false, false);
						if (AController* Ctrl = Character->GetController())
						{
							Ctrl->SetControlRotation(NewRotation);
						}
						Reply->SetBoolField(TEXT("ok"), true);
						Reply->SetStringField(TEXT("character_id"), CharacterId);
						Reply->SetArrayField(TEXT("location"), JsonArrayFromVector(Character->GetActorLocation()));
					}
				}
			}
			else
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), FString::Printf(TEXT("character_not_found:%s"), *CharacterId));
			}
		}
	}
	else if (Cmd == TEXT("get_character_rotation"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		if (!Request->TryGetObjectField(TEXT("args"), ArgsPtr) || !ArgsPtr || !ArgsPtr->IsValid())
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("get_character_rotation_requires_args"));
		}
		else
		{
			FString CharacterId;
			if (!(*ArgsPtr)->TryGetStringField(TEXT("character_id"), CharacterId))
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("get_character_rotation_requires_args.character_id"));
			}
			else if (ACharacter* Character = FindCharacterById(CharacterId))
			{
				Reply->SetBoolField(TEXT("ok"), true);
				Reply->SetStringField(TEXT("character_id"), CharacterId);
				Reply->SetArrayField(TEXT("rotation"), JsonArrayFromRotator(Character->GetActorRotation()));
			}
			else
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), FString::Printf(TEXT("character_not_found:%s"), *CharacterId));
			}
		}
	}
	else if (Cmd == TEXT("set_character_rotation"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		if (!Request->TryGetObjectField(TEXT("args"), ArgsPtr) || !ArgsPtr || !ArgsPtr->IsValid())
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("set_character_rotation_requires_args"));
		}
		else
		{
			FString CharacterId;
			const TArray<TSharedPtr<FJsonValue>>* RotationValues = nullptr;
			if (!(*ArgsPtr)->TryGetStringField(TEXT("character_id"), CharacterId))
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("set_character_rotation_requires_args.character_id"));
			}
			else if (!(*ArgsPtr)->TryGetArrayField(TEXT("rotation"), RotationValues))
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("set_character_rotation_requires_args.rotation"));
			}
			else if (ACharacter* Character = FindCharacterById(CharacterId))
			{
				FRotator NewRotation;
				FString ParseError;
				if (!ParseRot3FromJson(RotationValues, NewRotation, ParseError))
				{
					Reply->SetBoolField(TEXT("ok"), false);
					Reply->SetStringField(TEXT("error"), FString::Printf(TEXT("set_character_rotation_%s"), *ParseError));
				}
				else
				{
					Character->SetActorRotation(NewRotation);
					if (AController* Ctrl = Character->GetController())
					{
						Ctrl->SetControlRotation(NewRotation);
					}
					Reply->SetBoolField(TEXT("ok"), true);
					Reply->SetStringField(TEXT("character_id"), CharacterId);
					Reply->SetArrayField(TEXT("rotation"), JsonArrayFromRotator(Character->GetActorRotation()));
				}
			}
			else
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), FString::Printf(TEXT("character_not_found:%s"), *CharacterId));
			}
		}
	}
	else if (Cmd == TEXT("get_character_state"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		if (!Request->TryGetObjectField(TEXT("args"), ArgsPtr) || !ArgsPtr || !ArgsPtr->IsValid())
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("get_character_state_requires_args"));
		}
		else
		{
			FString CharacterId;
			if (!(*ArgsPtr)->TryGetStringField(TEXT("character_id"), CharacterId))
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("get_character_state_requires_args.character_id"));
			}
			else if (ACharacter* Character = FindCharacterById(CharacterId))
			{
				FString MovementState;
				FString Error;
				if (!TryGetMovementStateName(Character, MovementState, Error))
				{
					Reply->SetBoolField(TEXT("ok"), false);
					Reply->SetStringField(TEXT("error"), Error);
				}
				else
				{
					const FVector L = Character->GetActorLocation();
					const FRotator R = Character->GetActorRotation();
					const FVector V = Character->GetVelocity();
					float MaxWalkSpeed = 0.f;
					if (UCharacterMovementComponent* MC = Character->GetCharacterMovement())
					{
						MaxWalkSpeed = MC->MaxWalkSpeed;
					}
					const float Speed = V.Size();
					Reply->SetBoolField(TEXT("ok"), true);
					Reply->SetStringField(TEXT("character_id"), CharacterId);
					Reply->SetArrayField(TEXT("location"), JsonArrayFromVector(L));
					Reply->SetArrayField(TEXT("rotation"), JsonArrayFromRotator(R));
					Reply->SetArrayField(TEXT("velocity"), JsonArrayFromVector(V));
					Reply->SetStringField(TEXT("movement_state"), MovementState);
					Reply->SetNumberField(TEXT("max_walk_speed"), MaxWalkSpeed);
					Reply->SetNumberField(TEXT("speed"), Speed);
					Reply->SetBoolField(TEXT("is_moving"), Speed > 1.f);
				}
			}
			else
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), FString::Printf(TEXT("character_not_found:%s"), *CharacterId));
			}
		}
	}
	else if (Cmd == TEXT("set_character_speed"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		if (!Request->TryGetObjectField(TEXT("args"), ArgsPtr) || !ArgsPtr || !ArgsPtr->IsValid())
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("set_character_speed_requires_args"));
		}
		else
		{
			FString CharacterId;
			double Speed = 0.0;
			if (!(*ArgsPtr)->TryGetStringField(TEXT("character_id"), CharacterId))
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("set_character_speed_requires_args.character_id"));
			}
			else if (!(*ArgsPtr)->TryGetNumberField(TEXT("speed"), Speed))
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("set_character_speed_requires_args.speed"));
			}
			else if (ACharacter* Character = FindCharacterById(CharacterId))
			{
				if (UCharacterMovementComponent* MoveComp = Character->GetCharacterMovement())
				{
					const float SpeedValue = FMath::Max(0.f, static_cast<float>(Speed));
					MoveComp->MaxWalkSpeed = SpeedValue;
					MoveComp->MaxWalkSpeedCrouched = FMath::Min(MoveComp->MaxWalkSpeedCrouched, SpeedValue);
					Reply->SetBoolField(TEXT("ok"), true);
					Reply->SetStringField(TEXT("character_id"), CharacterId);
					Reply->SetNumberField(TEXT("speed"), SpeedValue);
				}
				else
				{
					Reply->SetBoolField(TEXT("ok"), false);
					Reply->SetStringField(TEXT("error"), TEXT("character_has_no_movement_component"));
				}
			}
			else
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), FString::Printf(TEXT("character_not_found:%s"), *CharacterId));
			}
		}
	}
	else if (Cmd == TEXT("capture_rgb"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		FString CameraId;
		FString SavePath;
		if (Request->TryGetObjectField(TEXT("args"), ArgsPtr) && ArgsPtr && (*ArgsPtr).IsValid())
		{
			(*ArgsPtr)->TryGetStringField(TEXT("camera_id"), CameraId);
			(*ArgsPtr)->TryGetStringField(TEXT("save_path"), SavePath);
		}

		UWorld* PlayWorld = GetActivePlayWorld();
		ASceneCapture2D* CaptureActor = FindCaptureActor(PlayWorld, CameraId);
		TArray<uint8> PngBytes;
		FString Error;
		int32 Width = 0;
		int32 Height = 0;
		if (CaptureActor && CaptureActor->GetCaptureComponent2D())
		{
			USceneCaptureComponent2D* RgbComp = CaptureActor->GetCaptureComponent2D();
			RgbComp->CaptureSource = ESceneCaptureSource::SCS_FinalColorLDR;
			// Persisting the rendering state lets temporal effects (TAA/TSR,
			// eye-adaptation, SSR/SSAO history) accumulate across sequential
			// captures instead of every CaptureScene() being a cold frame. This
			// is the single biggest anti-aliasing / sharpness win for a
			// SceneCapture2D. Only do this for the RGB camera -- the seg camera
			// must stay crisp so stencil-id colors aren't blended (which would
			// corrupt bbox extraction).
			RgbComp->bAlwaysPersistRenderingState = true;
			RgbComp->bCaptureEveryFrame = false;
			RgbComp->bCaptureOnMovement = false;
		}
		if (!BuildCapturePngBytes(CaptureActor, PngBytes, Width, Height, Error))
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), Error);
		}
		else
		{
			Reply->SetBoolField(TEXT("ok"), true);
			Reply->SetNumberField(TEXT("width"), Width);
			Reply->SetNumberField(TEXT("height"), Height);
			if (!SavePath.IsEmpty())
			{
				if (FFileHelper::SaveArrayToFile(PngBytes, *SavePath))
				{
					Reply->SetStringField(TEXT("saved_path"), SavePath);
				}
				else
				{
					Reply->SetBoolField(TEXT("ok"), false);
					Reply->SetStringField(TEXT("error"), TEXT("save_failed"));
				}
			}
			else
			{
				Reply->SetStringField(TEXT("data"), FBase64::Encode(PngBytes));
			}
		}
	}
	else if (Cmd == TEXT("capture_segmentation"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		FString CameraId;
		FString SavePath;
		if (Request->TryGetObjectField(TEXT("args"), ArgsPtr) && ArgsPtr && (*ArgsPtr).IsValid())
		{
			(*ArgsPtr)->TryGetStringField(TEXT("camera_id"), CameraId);
			(*ArgsPtr)->TryGetStringField(TEXT("save_path"), SavePath);
		}

		UWorld* PlayWorld = GetActivePlayWorld();
		ASceneCapture2D* CaptureActor = FindCaptureActor(PlayWorld, CameraId);
		TArray<uint8> PngBytes;
		FString Error;
		int32 Width = 0;
		int32 Height = 0;
		if (!BuildCapturePngBytes(CaptureActor, PngBytes, Width, Height, Error))
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), Error);
		}
		else
		{
			Reply->SetBoolField(TEXT("ok"), true);
			Reply->SetNumberField(TEXT("width"), Width);
			Reply->SetNumberField(TEXT("height"), Height);
			if (!SavePath.IsEmpty())
			{
				if (FFileHelper::SaveArrayToFile(PngBytes, *SavePath))
				{
					Reply->SetStringField(TEXT("saved_path"), SavePath);
				}
				else
				{
					Reply->SetBoolField(TEXT("ok"), false);
					Reply->SetStringField(TEXT("error"), TEXT("save_failed"));
				}
			}
			else
			{
				Reply->SetStringField(TEXT("data"), FBase64::Encode(PngBytes));
			}
		}
	}
	else if (Cmd == TEXT("capture_depth"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		FString CameraId;
		FString SavePath;
		if (Request->TryGetObjectField(TEXT("args"), ArgsPtr) && ArgsPtr && (*ArgsPtr).IsValid())
		{
			(*ArgsPtr)->TryGetStringField(TEXT("camera_id"), CameraId);
			(*ArgsPtr)->TryGetStringField(TEXT("save_path"), SavePath);
		}

		UWorld* PlayWorld = GetActivePlayWorld();
		ASceneCapture2D* CaptureActor = FindCaptureActor(PlayWorld, CameraId);
		TArray<uint8> PngBytes;
		FString Error;
		int32 Width = 0;
		int32 Height = 0;
		TSharedPtr<FJsonObject> Diag = MakeShared<FJsonObject>();
		if (!BuildDepthPngBytes16(CaptureActor, PngBytes, Width, Height, Error, Diag))
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), Error);
			Reply->SetObjectField(TEXT("diag"), Diag);
		}
		else
		{
			Reply->SetBoolField(TEXT("ok"), true);
			Reply->SetNumberField(TEXT("width"), Width);
			Reply->SetNumberField(TEXT("height"), Height);
			Reply->SetObjectField(TEXT("diag"), Diag);
			if (!SavePath.IsEmpty())
			{
				if (FFileHelper::SaveArrayToFile(PngBytes, *SavePath))
				{
					Reply->SetStringField(TEXT("saved_path"), SavePath);
				}
				else
				{
					Reply->SetBoolField(TEXT("ok"), false);
					Reply->SetStringField(TEXT("error"), TEXT("save_failed"));
				}
			}
			else
			{
				Reply->SetStringField(TEXT("data"), FBase64::Encode(PngBytes));
			}
		}
	}
	else if (Cmd == TEXT("get_stencil_map"))
	{
		CleanupStaleCharacterEntries();
		Reply->SetBoolField(TEXT("ok"), true);
		TSharedPtr<FJsonObject> Mapping = MakeShared<FJsonObject>();
		for (const TPair<FString, int32>& Pair : CharacterStencilIds)
		{
			Mapping->SetNumberField(Pair.Key, Pair.Value);
		}
		for (const TPair<FString, int32>& Pair : SceneStencilIds)
		{
			Mapping->SetNumberField(Pair.Key, Pair.Value);
		}
		Reply->SetObjectField(TEXT("mapping"), Mapping);
	}
	else if (Cmd == TEXT("refresh_scene_stencils"))
	{
		if (UWorld* PlayWorld = GetActivePlayWorld())
		{
			AssignSceneStencilIds(PlayWorld);
			Reply->SetBoolField(TEXT("ok"), true);
		}
		else
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("no_play_world"));
		}
	}
	else if (Cmd == TEXT("list_cameras"))
	{
		UWorld* PlayWorld = GetActivePlayWorld();
		if (!PlayWorld)
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("no_play_world"));
		}
		else
		{
			TArray<TSharedPtr<FJsonValue>> Cameras;
			for (TActorIterator<ASceneCapture2D> It(PlayWorld); It; ++It)
			{
				TSharedPtr<FJsonObject> Camera = MakeShared<FJsonObject>();
				Camera->SetStringField(TEXT("name"), It->GetName());
#if WITH_EDITOR
				Camera->SetStringField(TEXT("label"), It->GetActorLabel());
#endif
				TArray<TSharedPtr<FJsonValue>> Tags;
				for (const FName& Tag : It->Tags)
				{
					Tags.Add(MakeShared<FJsonValueString>(Tag.ToString()));
				}
				Camera->SetArrayField(TEXT("tags"), Tags);
				Cameras.Add(MakeShared<FJsonValueObject>(Camera));
			}

			Reply->SetBoolField(TEXT("ok"), true);
			Reply->SetArrayField(TEXT("cameras"), Cameras);
		}
	}
	else if (Cmd == TEXT("debug_segmentation_info"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		FString CameraId;
		if (Request->TryGetObjectField(TEXT("args"), ArgsPtr) && ArgsPtr && (*ArgsPtr).IsValid())
		{
			(*ArgsPtr)->TryGetStringField(TEXT("camera_id"), CameraId);
		}

		UWorld* PlayWorld = GetActivePlayWorld();
		if (!PlayWorld)
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("no_play_world"));
		}
		else
		{
			ASceneCapture2D* CaptureActor = FindCaptureActor(PlayWorld, CameraId);
			if (!CaptureActor || !CaptureActor->GetCaptureComponent2D())
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("camera_not_found"));
			}
			else
			{
				USceneCaptureComponent2D* CaptureComp = CaptureActor->GetCaptureComponent2D();
				TSharedPtr<FJsonObject> Info = MakeShared<FJsonObject>();
				Info->SetStringField(TEXT("camera_name"), CaptureActor->GetName());
#if WITH_EDITOR
				Info->SetStringField(TEXT("camera_label"), CaptureActor->GetActorLabel());
#endif
				Info->SetStringField(TEXT("capture_source"), CaptureSourceToString(CaptureComp->CaptureSource));
				Info->SetNumberField(TEXT("post_process_blends"), CaptureComp->PostProcessSettings.WeightedBlendables.Array.Num());
				Info->SetBoolField(TEXT("has_render_target"), CaptureComp->TextureTarget != nullptr);
				if (CaptureComp->TextureTarget)
				{
					Info->SetNumberField(TEXT("rt_width"), CaptureComp->TextureTarget->SizeX);
					Info->SetNumberField(TEXT("rt_height"), CaptureComp->TextureTarget->SizeY);
					Info->SetStringField(TEXT("rt_name"), CaptureComp->TextureTarget->GetName());
					Info->SetNumberField(TEXT("rt_format_index"), static_cast<int32>(CaptureComp->TextureTarget->RenderTargetFormat));
					Info->SetNumberField(TEXT("rt_pixel_format"), static_cast<int32>(CaptureComp->TextureTarget->GetFormat()));
					Info->SetStringField(TEXT("rt_pixel_format_name"), GetPixelFormatString(CaptureComp->TextureTarget->GetFormat()));
				}

				CleanupStaleCharacterEntries();
				TSharedPtr<FJsonObject> Mapping = MakeShared<FJsonObject>();
				for (const TPair<FString, int32>& Pair : CharacterStencilIds)
				{
					Mapping->SetNumberField(Pair.Key, Pair.Value);
				}
				for (const TPair<FString, int32>& Pair : SceneStencilIds)
				{
					Mapping->SetNumberField(Pair.Key, Pair.Value);
				}
				Info->SetObjectField(TEXT("stencil_map"), Mapping);

				Reply->SetBoolField(TEXT("ok"), true);
				Reply->SetObjectField(TEXT("info"), Info);
			}
		}
	}
	else if (Cmd == TEXT("get_positions_in_camera_view"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		if (!Request->TryGetObjectField(TEXT("args"), ArgsPtr) || !ArgsPtr || !ArgsPtr->IsValid())
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("get_positions_in_camera_view_requires_args"));
		}
		else
		{
			FString CameraId;
			(*ArgsPtr)->TryGetStringField(TEXT("camera_id"), CameraId);
			if (CameraId.IsEmpty())
			{
				(*ArgsPtr)->TryGetStringField(TEXT("camera_name"), CameraId);
			}

			double MinDistance = 300.0;
			double MaxDistance = 2000.0;
			double Spread = 0.8;
			double VerticalSpread = 10.0;
			double TraceExtent = 200000.0;
			int32 Count = 6;
			(*ArgsPtr)->TryGetNumberField(TEXT("min_distance"), MinDistance);
			(*ArgsPtr)->TryGetNumberField(TEXT("max_distance"), MaxDistance);
			(*ArgsPtr)->TryGetNumberField(TEXT("spread"), Spread);
			(*ArgsPtr)->TryGetNumberField(TEXT("vertical_spread_deg"), VerticalSpread);
			(*ArgsPtr)->TryGetNumberField(TEXT("trace_extent_cm"), TraceExtent);
			double RawCount = 0.0;
			if ((*ArgsPtr)->TryGetNumberField(TEXT("count"), RawCount))
			{
				Count = FMath::Max(0, static_cast<int32>(RawCount));
			}

			UWorld* PlayWorld = GetActivePlayWorld();
			if (!PlayWorld)
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("no_play_world"));
			}
			else
			{
				ASceneCapture2D* CaptureActor = FindCaptureActor(PlayWorld, CameraId);
				USceneCaptureComponent2D* CaptureComp = CaptureActor ? CaptureActor->GetCaptureComponent2D() : nullptr;
				if (!CaptureActor || !CaptureComp)
				{
					Reply->SetBoolField(TEXT("ok"), false);
					Reply->SetStringField(TEXT("error"), TEXT("camera_not_found"));
				}
				else
				{
					const FVector CameraLoc = CaptureActor->GetActorLocation();
					const FRotator CameraRot = CaptureActor->GetActorRotation();
					const float HalfFov = 0.5f * CaptureComp->FOVAngle;
					const float YawSpread = FMath::Clamp(static_cast<float>(Spread), 0.f, 1.f) * HalfFov;
					const float PitchSpread = static_cast<float>(VerticalSpread);

					TArray<TSharedPtr<FJsonValue>> Positions;
					for (int32 i = 0; i < Count; ++i)
					{
						const float Dist = FMath::FRandRange(static_cast<float>(MinDistance), static_cast<float>(MaxDistance));
						const float YawDeg = FMath::FRandRange(-YawSpread, YawSpread);
						const float PitchDeg = FMath::FRandRange(-PitchSpread, PitchSpread);
						const FRotator Offset(PitchDeg, YawDeg, 0.f);
						const FVector Dir = (CameraRot + Offset).Vector();
						const FVector Candidate = CameraLoc + Dir * Dist;

						FVector GroundPoint;
						if (TryGroundTraceAtCandidate(PlayWorld, Candidate, static_cast<float>(TraceExtent), GroundPoint))
						{
							Positions.Add(MakeShared<FJsonValueArray>(JsonArrayFromVector(GroundPoint)));
						}
					}

					Reply->SetBoolField(TEXT("ok"), true);
					Reply->SetStringField(TEXT("camera_id"), CaptureActor->GetName());
					Reply->SetArrayField(TEXT("positions"), Positions);
					Reply->SetNumberField(TEXT("count_returned"), Positions.Num());
					Reply->SetNumberField(TEXT("count_requested"), Count);
				}
			}
		}
	}
	else if (Cmd == TEXT("get_positions_in_radius"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		if (!Request->TryGetObjectField(TEXT("args"), ArgsPtr) || !ArgsPtr || !ArgsPtr->IsValid())
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("get_positions_in_radius_requires_args"));
		}
		else
		{
			const TArray<TSharedPtr<FJsonValue>>* CenterValues = nullptr;
			double MaxRadius = 0.0;
			double MinRadius = 0.0;
			int32 Count = 6;
			if (!(*ArgsPtr)->TryGetArrayField(TEXT("center"), CenterValues))
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("get_positions_in_radius_requires_args.center_xyz"));
			}
			else if (!(*ArgsPtr)->TryGetNumberField(TEXT("max_radius"), MaxRadius))
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("get_positions_in_radius_requires_args.max_radius"));
			}
			else
			{
				FVector Center;
				FString ParseError;
				(*ArgsPtr)->TryGetNumberField(TEXT("min_radius"), MinRadius);
				double TraceExtent = 200000.0;
				(*ArgsPtr)->TryGetNumberField(TEXT("trace_extent_cm"), TraceExtent);
				double RawCount = 0.0;
				if ((*ArgsPtr)->TryGetNumberField(TEXT("count"), RawCount))
				{
					Count = FMath::Max(0, static_cast<int32>(RawCount));
				}
				if (!ParseVec3FromJson(CenterValues, Center, ParseError))
				{
					Reply->SetBoolField(TEXT("ok"), false);
					Reply->SetStringField(TEXT("error"), FString::Printf(TEXT("get_positions_in_radius_%s"), *ParseError));
				}
				else if (UWorld* PlayWorld = GetActivePlayWorld())
				{
					TArray<TSharedPtr<FJsonValue>> Positions;
					for (int32 i = 0; i < Count; ++i)
					{
						const float Theta = FMath::FRandRange(0.f, 2.f * PI);
						const float Radius = FMath::FRandRange(static_cast<float>(MinRadius), static_cast<float>(MaxRadius));
						const FVector Candidate(
							Center.X + Radius * FMath::Cos(Theta),
							Center.Y + Radius * FMath::Sin(Theta),
							Center.Z);

						FVector GroundPoint;
						if (TryGroundTraceAtCandidate(PlayWorld, Candidate, static_cast<float>(TraceExtent), GroundPoint))
						{
							Positions.Add(MakeShared<FJsonValueArray>(JsonArrayFromVector(GroundPoint)));
						}
					}

					Reply->SetBoolField(TEXT("ok"), true);
					Reply->SetArrayField(TEXT("positions"), Positions);
					Reply->SetNumberField(TEXT("count_returned"), Positions.Num());
					Reply->SetNumberField(TEXT("count_requested"), Count);
				}
				else
				{
					Reply->SetBoolField(TEXT("ok"), false);
					Reply->SetStringField(TEXT("error"), TEXT("no_play_world"));
				}
			}
		}
	}
	else if (Cmd == TEXT("get_camera_pose"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		FString CameraId;
		if (Request->TryGetObjectField(TEXT("args"), ArgsPtr) && ArgsPtr && (*ArgsPtr).IsValid())
		{
			(*ArgsPtr)->TryGetStringField(TEXT("camera_id"), CameraId);
		}

		UWorld* PlayWorld = GetActivePlayWorld();
		if (!PlayWorld)
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("no_play_world"));
		}
		else
		{
			ASceneCapture2D* CaptureActor = FindCaptureActor(PlayWorld, CameraId);
			USceneCaptureComponent2D* CaptureComp = CaptureActor ? CaptureActor->GetCaptureComponent2D() : nullptr;
			if (!CaptureActor || !CaptureComp)
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("camera_not_found"));
			}
			else
			{
				Reply->SetBoolField(TEXT("ok"), true);
				Reply->SetStringField(TEXT("camera_id"), CaptureActor->GetName());
				Reply->SetArrayField(TEXT("location"), JsonArrayFromVector(CaptureActor->GetActorLocation()));
				Reply->SetArrayField(TEXT("rotation"), JsonArrayFromRotator(CaptureActor->GetActorRotation()));
				Reply->SetNumberField(TEXT("fov"), CaptureComp->FOVAngle);
				if (CaptureComp->TextureTarget)
				{
					Reply->SetNumberField(TEXT("rt_width"), CaptureComp->TextureTarget->SizeX);
					Reply->SetNumberField(TEXT("rt_height"), CaptureComp->TextureTarget->SizeY);
				}
			}
		}
	}
	else if (Cmd == TEXT("set_camera_pose"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		if (!Request->TryGetObjectField(TEXT("args"), ArgsPtr) || !ArgsPtr || !ArgsPtr->IsValid())
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("set_camera_pose_requires_args"));
		}
		else
		{
			FString CameraId;
			(*ArgsPtr)->TryGetStringField(TEXT("camera_id"), CameraId);

			UWorld* PlayWorld = GetActivePlayWorld();
			if (!PlayWorld)
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("no_play_world"));
			}
			else
			{
				ASceneCapture2D* CaptureActor = FindCaptureActor(PlayWorld, CameraId);
				USceneCaptureComponent2D* CaptureComp = CaptureActor ? CaptureActor->GetCaptureComponent2D() : nullptr;
				if (!CaptureActor || !CaptureComp)
				{
					Reply->SetBoolField(TEXT("ok"), false);
					Reply->SetStringField(TEXT("error"), TEXT("camera_not_found"));
				}
				else
				{
					const TArray<TSharedPtr<FJsonValue>>* LocationValues = nullptr;
					const TArray<TSharedPtr<FJsonValue>>* RotationValues = nullptr;
					FString ParseError;
					bool bOk = true;

					if ((*ArgsPtr)->TryGetArrayField(TEXT("location"), LocationValues) && LocationValues)
					{
						FVector NewLoc;
						if (!ParseVec3FromJson(LocationValues, NewLoc, ParseError))
						{
							bOk = false;
							Reply->SetBoolField(TEXT("ok"), false);
							Reply->SetStringField(TEXT("error"), FString::Printf(TEXT("set_camera_pose_%s"), *ParseError));
						}
						else
						{
							CaptureActor->SetActorLocation(NewLoc);
						}
					}

					if (bOk && (*ArgsPtr)->TryGetArrayField(TEXT("rotation"), RotationValues) && RotationValues)
					{
						FRotator NewRot;
						if (!ParseRot3FromJson(RotationValues, NewRot, ParseError))
						{
							bOk = false;
							Reply->SetBoolField(TEXT("ok"), false);
							Reply->SetStringField(TEXT("error"), FString::Printf(TEXT("set_camera_pose_%s"), *ParseError));
						}
						else
						{
							CaptureActor->SetActorRotation(NewRot);
						}
					}

					double NewFov = 0.0;
					if (bOk && (*ArgsPtr)->TryGetNumberField(TEXT("fov"), NewFov))
					{
						CaptureComp->FOVAngle = static_cast<float>(NewFov);
					}

					if (bOk)
					{
						Reply->SetBoolField(TEXT("ok"), true);
						Reply->SetStringField(TEXT("camera_id"), CaptureActor->GetName());
						Reply->SetArrayField(TEXT("location"), JsonArrayFromVector(CaptureActor->GetActorLocation()));
						Reply->SetArrayField(TEXT("rotation"), JsonArrayFromRotator(CaptureActor->GetActorRotation()));
						Reply->SetNumberField(TEXT("fov"), CaptureComp->FOVAngle);
					}
				}
			}
		}
	}
	else if (Cmd == TEXT("line_trace"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		if (!Request->TryGetObjectField(TEXT("args"), ArgsPtr) || !ArgsPtr || !ArgsPtr->IsValid())
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("line_trace_requires_args"));
		}
		else
		{
			const TArray<TSharedPtr<FJsonValue>>* StartValues = nullptr;
			const TArray<TSharedPtr<FJsonValue>>* EndValues = nullptr;
			FString ChannelName = TEXT("WorldStatic");
			(*ArgsPtr)->TryGetStringField(TEXT("channel"), ChannelName);

			if (!(*ArgsPtr)->TryGetArrayField(TEXT("start"), StartValues) || !(*ArgsPtr)->TryGetArrayField(TEXT("end"), EndValues))
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("line_trace_requires_args.start_end_xyz"));
			}
			else if (UWorld* PlayWorld = GetActivePlayWorld())
			{
				FVector Start;
				FVector End;
				FString ParseError;
				if (!ParseVec3FromJson(StartValues, Start, ParseError) || !ParseVec3FromJson(EndValues, End, ParseError))
				{
					Reply->SetBoolField(TEXT("ok"), false);
					Reply->SetStringField(TEXT("error"), FString::Printf(TEXT("line_trace_%s"), *ParseError));
				}
				else
				{
					FCollisionQueryParams Params(SCENE_QUERY_STAT(BridgeLineTrace), false);
					FHitResult Hit;
					const ECollisionChannel Channel = TraceChannelFromString(ChannelName);
					if (PlayWorld->LineTraceSingleByChannel(Hit, Start, End, Channel, Params))
					{
						Reply->SetBoolField(TEXT("ok"), true);
						Reply->SetBoolField(TEXT("hit"), true);
						Reply->SetArrayField(TEXT("impact_point"), JsonArrayFromVector(Hit.ImpactPoint));
						Reply->SetArrayField(TEXT("impact_normal"), JsonArrayFromVector(Hit.ImpactNormal));
						Reply->SetNumberField(TEXT("distance"), Hit.Distance);
						if (Hit.GetActor())
						{
							Reply->SetStringField(TEXT("hit_actor_name"), Hit.GetActor()->GetName());
						}
						if (Hit.GetComponent())
						{
							Reply->SetStringField(TEXT("hit_component_name"), Hit.GetComponent()->GetName());
						}
					}
					else
					{
						Reply->SetBoolField(TEXT("ok"), true);
						Reply->SetBoolField(TEXT("hit"), false);
					}
				}
			}
			else
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("no_play_world"));
			}
		}
	}
	else if (Cmd == TEXT("set_sun_lighting"))
	{
		// With args: apply the provided pitch/yaw/intensity/temperature (any
		// omitted field keeps its current value). With no args: act as a getter
		// and just return the sun's current state -- this lets clients read the
		// baseline so they can apply a small *relative* time-of-day jitter
		// without knowing the level's authored sun orientation up front.
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		const bool bHasArgs = Request->TryGetObjectField(TEXT("args"), ArgsPtr) && ArgsPtr && ArgsPtr->IsValid();
		if (UWorld* PlayWorld = GetActivePlayWorld())
		{
			ADirectionalLight* Sun = FindDirectionalLight(PlayWorld);
			UDirectionalLightComponent* SunComp = Sun ? Sun->GetComponent() : nullptr;
			if (!Sun || !SunComp)
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("directional_light_not_found"));
			}
			else
			{
				if (bHasArgs)
				{
					double Pitch = Sun->GetActorRotation().Pitch;
					double Yaw = Sun->GetActorRotation().Yaw;
					double Intensity = SunComp->Intensity;
					double Temperature = SunComp->Temperature;
					(*ArgsPtr)->TryGetNumberField(TEXT("pitch"), Pitch);
					(*ArgsPtr)->TryGetNumberField(TEXT("yaw"), Yaw);
					(*ArgsPtr)->TryGetNumberField(TEXT("intensity"), Intensity);
					(*ArgsPtr)->TryGetNumberField(TEXT("temperature"), Temperature);

					const FRotator NewRotation(static_cast<float>(Pitch), static_cast<float>(Yaw), 0.0f);
					Sun->SetActorRotation(NewRotation);
					SunComp->SetMobility(EComponentMobility::Movable);
					SunComp->SetUseTemperature(true);
					SunComp->SetTemperature(static_cast<float>(Temperature));
					SunComp->SetIntensity(static_cast<float>(Intensity));
					SunComp->MarkRenderStateDirty();

					if (ASkyLight* SkyLight = FindSkyLight(PlayWorld))
					{
						if (USkyLightComponent* SkyComp = SkyLight->GetLightComponent())
						{
							SkyComp->SetMobility(EComponentMobility::Movable);
							SkyComp->RecaptureSky();
						}
					}
				}

				Reply->SetBoolField(TEXT("ok"), true);
				Reply->SetArrayField(TEXT("rotation"), JsonArrayFromRotator(Sun->GetActorRotation()));
				Reply->SetNumberField(TEXT("intensity"), SunComp->Intensity);
				Reply->SetNumberField(TEXT("temperature"), SunComp->Temperature);
			}
		}
		else
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("no_play_world"));
		}
	}
	else if (Cmd == TEXT("set_sky"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		if (!Request->TryGetObjectField(TEXT("args"), ArgsPtr) || !ArgsPtr || !ArgsPtr->IsValid())
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("set_sky_requires_args"));
		}
		else if (UWorld* PlayWorld = GetActivePlayWorld())
		{
			double FogDensity = -1.0;
			double SkyLightIntensity = -1.0;
			double RayleighScale = -1.0;
			(*ArgsPtr)->TryGetNumberField(TEXT("fog_density"), FogDensity);
			(*ArgsPtr)->TryGetNumberField(TEXT("sky_light_intensity"), SkyLightIntensity);
			(*ArgsPtr)->TryGetNumberField(TEXT("rayleigh_scattering_scale"), RayleighScale);

			if (FogDensity >= 0.0)
			{
				if (AExponentialHeightFog* Fog = FindExponentialHeightFog(PlayWorld))
				{
					if (UExponentialHeightFogComponent* FogComp = Fog->GetComponent())
					{
						FogComp->SetFogDensity(static_cast<float>(FogDensity));
						FogComp->MarkRenderStateDirty();
					}
				}
			}

			if (SkyLightIntensity >= 0.0)
			{
				if (ASkyLight* SkyLight = FindSkyLight(PlayWorld))
				{
					if (USkyLightComponent* SkyComp = SkyLight->GetLightComponent())
					{
						SkyComp->SetMobility(EComponentMobility::Movable);
						SkyComp->SetIntensity(static_cast<float>(SkyLightIntensity));
						SkyComp->RecaptureSky();
					}
				}
			}

			if (RayleighScale >= 0.0)
			{
				if (ASkyAtmosphere* SkyAtmo = FindSkyAtmosphere(PlayWorld))
				{
					if (USkyAtmosphereComponent* AtmoComp = SkyAtmo->GetComponent())
					{
						AtmoComp->SetRayleighScatteringScale(static_cast<float>(RayleighScale));
						AtmoComp->MarkRenderStateDirty();
					}
				}
			}

			Reply->SetBoolField(TEXT("ok"), true);
			if (FogDensity >= 0.0)
			{
				Reply->SetNumberField(TEXT("fog_density"), FogDensity);
			}
			if (SkyLightIntensity >= 0.0)
			{
				Reply->SetNumberField(TEXT("sky_light_intensity"), SkyLightIntensity);
			}
			if (RayleighScale >= 0.0)
			{
				Reply->SetNumberField(TEXT("rayleigh_scattering_scale"), RayleighScale);
			}
		}
		else
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("no_play_world"));
		}
	}
	else if (Cmd == TEXT("set_capture_post_process"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		if (!Request->TryGetObjectField(TEXT("args"), ArgsPtr) || !ArgsPtr || !ArgsPtr->IsValid())
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("set_capture_post_process_requires_args"));
		}
		else
		{
			FString CameraId;
			(*ArgsPtr)->TryGetStringField(TEXT("camera_id"), CameraId);

			UWorld* PlayWorld = GetActivePlayWorld();
			if (!PlayWorld)
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("no_play_world"));
			}
			else
			{
				ASceneCapture2D* CaptureActor = FindCaptureActor(PlayWorld, CameraId);
				USceneCaptureComponent2D* CaptureComp = CaptureActor ? CaptureActor->GetCaptureComponent2D() : nullptr;
				if (!CaptureActor || !CaptureComp)
				{
					Reply->SetBoolField(TEXT("ok"), false);
					Reply->SetStringField(TEXT("error"), TEXT("camera_not_found"));
				}
				else
				{
					FPostProcessSettings& PP = CaptureComp->PostProcessSettings;

					double Exposure = 0.0;
					if ((*ArgsPtr)->TryGetNumberField(TEXT("exposure"), Exposure))
					{
						// Apply exposure as a bias on top of the engine's adaptive
						// auto-exposure rather than forcing manual exposure. Forcing
						// AEM_Manual here makes the capture ignore scene luminance and
						// produces near-black frames when the randomized sun intensity
						// is modest. Keeping auto-exposure on lets the frame stay
						// correctly exposed while the bias still nudges it brighter/darker.
						PP.bOverride_AutoExposureBias = true;
						PP.AutoExposureBias = static_cast<float>(Exposure);
					}

					double Contrast = 0.0;
					if ((*ArgsPtr)->TryGetNumberField(TEXT("contrast"), Contrast))
					{
						PP.bOverride_ColorContrast = true;
						PP.ColorContrast = FVector4(
							static_cast<float>(Contrast),
							static_cast<float>(Contrast),
							static_cast<float>(Contrast),
							1.0f);
					}

					double Saturation = 0.0;
					if ((*ArgsPtr)->TryGetNumberField(TEXT("saturation"), Saturation))
					{
						PP.bOverride_ColorSaturation = true;
						PP.ColorSaturation = FVector4(
							static_cast<float>(Saturation),
							static_cast<float>(Saturation),
							static_cast<float>(Saturation),
							1.0f);
					}

					double WhiteTemp = 0.0;
					if ((*ArgsPtr)->TryGetNumberField(TEXT("white_balance_temp"), WhiteTemp))
					{
						PP.bOverride_WhiteTemp = true;
						PP.WhiteTemp = static_cast<float>(WhiteTemp);
					}

					double WhiteTint = 0.0;
					if ((*ArgsPtr)->TryGetNumberField(TEXT("white_balance_tint"), WhiteTint))
					{
						PP.bOverride_WhiteTint = true;
						PP.WhiteTint = static_cast<float>(WhiteTint);
					}

					double Vignette = -1.0;
					if ((*ArgsPtr)->TryGetNumberField(TEXT("vignette"), Vignette))
					{
						PP.bOverride_VignetteIntensity = true;
						PP.VignetteIntensity = static_cast<float>(Vignette);
					}

					CaptureComp->PostProcessBlendWeight = 1.0f;
					CaptureComp->MarkRenderStateDirty();

					Reply->SetBoolField(TEXT("ok"), true);
					Reply->SetStringField(TEXT("camera_id"), CaptureActor->GetName());
					if ((*ArgsPtr)->HasField(TEXT("exposure")))
					{
						Reply->SetNumberField(TEXT("exposure"), PP.AutoExposureBias);
					}
					if ((*ArgsPtr)->HasField(TEXT("contrast")))
					{
						Reply->SetNumberField(TEXT("contrast"), PP.ColorContrast.X);
					}
					if ((*ArgsPtr)->HasField(TEXT("saturation")))
					{
						Reply->SetNumberField(TEXT("saturation"), PP.ColorSaturation.X);
					}
					if ((*ArgsPtr)->HasField(TEXT("white_balance_temp")))
					{
						Reply->SetNumberField(TEXT("white_balance_temp"), PP.WhiteTemp);
					}
					if ((*ArgsPtr)->HasField(TEXT("white_balance_tint")))
					{
						Reply->SetNumberField(TEXT("white_balance_tint"), PP.WhiteTint);
					}
					if ((*ArgsPtr)->HasField(TEXT("vignette")))
					{
						Reply->SetNumberField(TEXT("vignette"), PP.VignetteIntensity);
					}
				}
			}
		}
	}
	else if (Cmd == TEXT("set_random_seed"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		int32 SeedToUse = static_cast<int32>(FDateTime::Now().GetTicks());
		if (Request->TryGetObjectField(TEXT("args"), ArgsPtr) && ArgsPtr && (*ArgsPtr).IsValid())
		{
			double SeedValue = 0.0;
			if ((*ArgsPtr)->TryGetNumberField(TEXT("seed"), SeedValue))
			{
				SeedToUse = static_cast<int32>(SeedValue);
			}
		}
		FMath::RandInit(SeedToUse);
		FMath::SRandInit(SeedToUse);
		Reply->SetBoolField(TEXT("ok"), true);
		Reply->SetNumberField(TEXT("seed"), SeedToUse);
	}
	else if (Cmd == TEXT("set_paused"))
	{
		const TSharedPtr<FJsonObject>* ArgsPtr = nullptr;
		if (!Request->TryGetObjectField(TEXT("args"), ArgsPtr) || !ArgsPtr || !ArgsPtr->IsValid())
		{
			Reply->SetBoolField(TEXT("ok"), false);
			Reply->SetStringField(TEXT("error"), TEXT("set_paused_requires_args"));
		}
		else
		{
			bool bPaused = false;
			if (!(*ArgsPtr)->TryGetBoolField(TEXT("paused"), bPaused))
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("set_paused_requires_args.paused"));
			}
			else if (UWorld* PlayWorld = GetActivePlayWorld())
			{
				UGameplayStatics::SetGamePaused(PlayWorld, bPaused);
				Reply->SetBoolField(TEXT("ok"), true);
				Reply->SetBoolField(TEXT("paused"), bPaused);
			}
			else
			{
				Reply->SetBoolField(TEXT("ok"), false);
				Reply->SetStringField(TEXT("error"), TEXT("no_play_world"));
			}
		}
	}
	else
	{
		Reply->SetBoolField(TEXT("ok"), false);
		Reply->SetStringField(TEXT("error"), FString::Printf(TEXT("unknown_cmd:%s"), *Cmd));
	}

	SendJsonLine(Client.Socket, Reply);
}

void UUEBridgeEngineSubsystem::SendJsonLine(FSocket* ClientSocket, const TSharedPtr<FJsonObject>& Payload) const
{
	if (!ClientSocket || !Payload.IsValid())
	{
		return;
	}

	FString OutString;
	const TSharedRef<TJsonWriter<TCHAR, TCondensedJsonPrintPolicy<TCHAR>>> Writer =
		TJsonWriterFactory<TCHAR, TCondensedJsonPrintPolicy<TCHAR>>::Create(&OutString);
	FJsonSerializer::Serialize(Payload.ToSharedRef(), Writer);

	FTCHARToUTF8 Utf8(*OutString);
	TArray<uint8> Bytes;
	Bytes.Append(reinterpret_cast<const uint8*>(Utf8.Get()), Utf8.Length());
	Bytes.Add(static_cast<uint8>('\n'));

	int32 TotalSent = 0;
	while (TotalSent < Bytes.Num())
	{
		int32 Sent = 0;
		if (!ClientSocket->Send(Bytes.GetData() + TotalSent, Bytes.Num() - TotalSent, Sent) || Sent <= 0)
		{
			break;
		}
		TotalSent += Sent;
	}
}

UWorld* UUEBridgeEngineSubsystem::GetActivePlayWorld() const
{
	if (!GEngine)
	{
		return nullptr;
	}

	for (const FWorldContext& WorldContext : GEngine->GetWorldContexts())
	{
		if (WorldContext.WorldType == EWorldType::PIE || WorldContext.WorldType == EWorldType::Game)
		{
			if (UWorld* World = WorldContext.World())
			{
				return World;
			}
		}
	}

	return nullptr;
}

ACharacter* UUEBridgeEngineSubsystem::FindCharacterById(const FString& CharacterId)
{
	if (TWeakObjectPtr<ACharacter>* ExistingCharacter = SpawnedCharacters.Find(CharacterId))
	{
		if (ExistingCharacter->IsValid())
		{
			return ExistingCharacter->Get();
		}

		SpawnedCharacters.Remove(CharacterId);
		CharacterStencilIds.Remove(CharacterId);
	}

	return nullptr;
}

ACharacter* UUEBridgeEngineSubsystem::SpawnCharacterWithId(
	UWorld* World,
	const FString& CharacterId,
	const FVector& Location,
	const FString& BlueprintPath,
	const FString& MeshPath,
	float YawDegrees,
	float UniformScale,
	FString& OutError)
{
	if (!World)
	{
		OutError = TEXT("invalid_world");
		return nullptr;
	}

	if (CharacterId.IsEmpty())
	{
		OutError = TEXT("empty_character_id");
		return nullptr;
	}

	CleanupStaleCharacterEntries();

	if (FindCharacterById(CharacterId))
	{
		OutError = FString::Printf(TEXT("character_id_exists:%s"), *CharacterId);
		return nullptr;
	}

	const FString ClassPath = BlueprintPath.IsEmpty() ? FString(DefaultCharacterClassPath) : BlueprintPath;
	UClass* CharacterClass = LoadClass<ACharacter>(nullptr, *ClassPath);
	if (!CharacterClass)
	{
		OutError = FString::Printf(TEXT("failed_to_load_character_class:%s"), *ClassPath);
		return nullptr;
	}

	FActorSpawnParameters SpawnParams;
	SpawnParams.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AdjustIfPossibleButAlwaysSpawn;

	const FRotator SpawnRotation(0.0f, YawDegrees, 0.0f);
	ACharacter* NewCharacter = World->SpawnActor<ACharacter>(CharacterClass, FTransform(SpawnRotation, Location), SpawnParams);
	if (!NewCharacter)
	{
		OutError = TEXT("spawn_actor_failed");
		return nullptr;
	}

	if (!FMath::IsNearlyEqual(UniformScale, 1.0f))
	{
		NewCharacter->SetActorScale3D(FVector(UniformScale));
	}

	if (UCharacterMovementComponent* MoveComp = NewCharacter->GetCharacterMovement())
	{
		MoveComp->SetComponentTickEnabled(true);
		MoveComp->GravityScale = FMath::Max(MoveComp->GravityScale, 1.0f);
		MoveComp->SetMovementMode(MOVE_Walking);
	}

	if (!MeshPath.IsEmpty())
	{
		USkeletalMesh* SkeletalMesh = LoadObject<USkeletalMesh>(nullptr, *MeshPath);
		if (!SkeletalMesh)
		{
			NewCharacter->Destroy();
			OutError = FString::Printf(TEXT("failed_to_load_skeletal_mesh:%s"), *MeshPath);
			return nullptr;
		}

		USkeletalMeshComponent* MeshComp = NewCharacter->GetMesh();
		if (!MeshComp)
		{
			NewCharacter->Destroy();
			OutError = TEXT("character_has_no_mesh");
			return nullptr;
		}

		UClass* ExistingAnimClass = MeshComp->GetAnimClass();
		MeshComp->SetSkeletalMesh(SkeletalMesh, true);
		MeshComp->SetAnimationMode(EAnimationMode::AnimationBlueprint);
		if (ExistingAnimClass)
		{
			MeshComp->SetAnimInstanceClass(ExistingAnimClass);
		}
		MeshComp->SetComponentTickEnabled(true);
		MeshComp->InitAnim(true);
	}

	AAIController* AIController = World->SpawnActor<AAIController>(AAIController::StaticClass(), FTransform::Identity);
	if (!AIController)
	{
		NewCharacter->Destroy();
		OutError = TEXT("spawn_ai_controller_failed");
		return nullptr;
	}

	AIController->Possess(NewCharacter);
	AIController->SetControlRotation(SpawnRotation);
	if (UCharacterMovementComponent* MoveComp = NewCharacter->GetCharacterMovement())
	{
		MoveComp->SetMovementMode(MOVE_Walking);
		// Face travel direction during AI MoveTo. Some blueprints (e.g. X_BP)
		// ship with controller-yaw orientation, which makes the body keep its
		// spawn yaw and slide sideways instead of turning to walk forward.
		MoveComp->bOrientRotationToMovement = true;
		MoveComp->bUseControllerDesiredRotation = false;
		if (MoveComp->RotationRate.Yaw <= 0.0f)
		{
			MoveComp->RotationRate = FRotator(0.0f, 360.0f, 0.0f);
		}
	}
	NewCharacter->bUseControllerRotationYaw = false;
	NewCharacter->bUseControllerRotationPitch = false;
	NewCharacter->bUseControllerRotationRoll = false;

	const int32 StencilId = GetOrAssignStencilId(CharacterId);
	ApplyStencilToActor(NewCharacter, StencilId);

	SpawnedCharacters.Add(CharacterId, NewCharacter);
	return NewCharacter;
}

int32 UUEBridgeEngineSubsystem::GetOrAssignStencilId(const FString& CharacterId)
{
	// Drop any stale entries before consulting the map so we don't hand out an
	// id whose previous owner has already been destroyed (and whose slot may
	// have been reclaimed by a scene actor).
	CleanupStaleCharacterEntries();
	if (const int32* Existing = CharacterStencilIds.Find(CharacterId))
	{
		return *Existing;
	}

	const auto IsStencilUsed = [this](int32 StencilId)
	{
		for (const TPair<FString, int32>& Pair : CharacterStencilIds)
		{
			if (Pair.Value == StencilId)
			{
				return true;
			}
		}
		for (const TPair<FString, int32>& Pair : SceneStencilIds)
		{
			if (Pair.Value == StencilId)
			{
				return true;
			}
		}
		return false;
	};

	// Scan from 255 downward for the first id not claimed by any character or
	// scene actor. Going top-down keeps character ids visually distinct from
	// scene-actor ids (which tend to fill from 3 upward) and — crucially —
	// avoids any reliance on a NextStencilId cursor that can fall out of sync
	// with SceneStencilIds across refresh_scene_stencils calls.
	for (int32 Candidate = 255; Candidate >= SegClassActor; --Candidate)
	{
		if (Candidate == SegClassSky || Candidate == SegClassGround)
		{
			continue;
		}
		if (IsStencilUsed(Candidate))
		{
			continue;
		}
		CharacterStencilIds.Add(CharacterId, Candidate);
		NextStencilId = Candidate; // kept for compatibility with scene assignment
		return Candidate;
	}

	// Fallback if every id in [3, 255] is in use (should never happen).
	CharacterStencilIds.Add(CharacterId, SegClassActor);
	return SegClassActor;
}

void UUEBridgeEngineSubsystem::CleanupStaleCharacterEntries()
{
	for (auto It = SpawnedCharacters.CreateIterator(); It; ++It)
	{
		if (!It.Value().IsValid())
		{
			CharacterStencilIds.Remove(It.Key());
			It.RemoveCurrent();
		}
	}
}

void UUEBridgeEngineSubsystem::AssignSceneStencilIds(UWorld* World)
{
	if (!World)
	{
		return;
	}

	SceneStencilIds.Reset();

	for (TActorIterator<AActor> It(World); It; ++It)
	{
		AActor* Actor = *It;
		if (!Actor)
		{
			continue;
		}

		// Skip the spawned character itself, and any actor attached to or owned
		// by a spawned character (weapons / gear / ChildActorComponent spawns).
		// Otherwise those children get assigned scene stencil ids and the
		// character shows up as several distinct ids in the seg mask.
		bool bBelongsToSpawnedCharacter = false;
		for (const TPair<FString, TWeakObjectPtr<ACharacter>>& Pair : SpawnedCharacters)
		{
			ACharacter* SpawnedOwner = Pair.Value.Get();
			if (!SpawnedOwner)
			{
				continue;
			}
			if (SpawnedOwner == Actor)
			{
				bBelongsToSpawnedCharacter = true;
				break;
			}
			// Walk the full owner chain (covers ChildActorComponent spawns whose
			// Owner is the parent character) and the full attach chain.
			AActor* OwnerChain = Actor->GetOwner();
			while (OwnerChain)
			{
				if (OwnerChain == SpawnedOwner)
				{
					bBelongsToSpawnedCharacter = true;
					break;
				}
				OwnerChain = OwnerChain->GetOwner();
			}
			if (bBelongsToSpawnedCharacter)
			{
				break;
			}
			AActor* AttachParent = Actor->GetAttachParentActor();
			while (AttachParent)
			{
				if (AttachParent == SpawnedOwner)
				{
					bBelongsToSpawnedCharacter = true;
					break;
				}
				AttachParent = AttachParent->GetAttachParentActor();
			}
			if (bBelongsToSpawnedCharacter)
			{
				break;
			}
		}
		if (bBelongsToSpawnedCharacter)
		{
			continue;
		}

		const FString Name = Actor->GetName();
		const FString ClassName = Actor->GetClass() ? Actor->GetClass()->GetName() : FString();
		const bool bIsUtilityActor =
			Name.Contains(TEXT("SceneCapture"), ESearchCase::IgnoreCase) ||
			Name.Contains(TEXT("PostProcess"), ESearchCase::IgnoreCase) ||
			Name.Contains(TEXT("NavMesh"), ESearchCase::IgnoreCase) ||
			Name.Contains(TEXT("PlayerStart"), ESearchCase::IgnoreCase) ||
			Name.Contains(TEXT("Light"), ESearchCase::IgnoreCase) ||
			Name.Contains(TEXT("Fog"), ESearchCase::IgnoreCase) ||
			ClassName.Contains(TEXT("SceneCapture"), ESearchCase::IgnoreCase) ||
			ClassName.Contains(TEXT("PostProcess"), ESearchCase::IgnoreCase) ||
			ClassName.Contains(TEXT("NavMesh"), ESearchCase::IgnoreCase) ||
			ClassName.Contains(TEXT("PlayerStart"), ESearchCase::IgnoreCase) ||
			ClassName.Contains(TEXT("Light"), ESearchCase::IgnoreCase) ||
			ClassName.Contains(TEXT("Fog"), ESearchCase::IgnoreCase);

		if (bIsUtilityActor)
		{
			continue;
		}

		const FString Key = BuildSceneActorKey(Actor);
		int32 StencilId = SegClassActor;
		if (Name.Contains(TEXT("Sky"), ESearchCase::IgnoreCase) || ClassName.Contains(TEXT("Sky"), ESearchCase::IgnoreCase))
		{
			StencilId = SegClassSky;
		}
		else if (Name.Contains(TEXT("Landscape"), ESearchCase::IgnoreCase) || Name.Contains(TEXT("Terrain"), ESearchCase::IgnoreCase) ||
			Name.Contains(TEXT("Ground"), ESearchCase::IgnoreCase) || ClassName.Contains(TEXT("Landscape"), ESearchCase::IgnoreCase))
		{
			StencilId = SegClassGround;
		}
		else
		{
			// Each non-background actor gets a stable per-actor stencil ID.
			if (const int32* Existing = SceneStencilIds.Find(Key))
			{
				StencilId = *Existing;
			}
			else
			{
				// Scan upward from 3 for the first id no character or scene
				// actor has already claimed. Going bottom-up here mirrors the
				// top-down scan used for character spawns so the two ranges
				// stay visually separated (scene at low ids, characters at
				// high ids).
				StencilId = SegClassActor;
				for (int32 Candidate = SegClassActor; Candidate <= 255; ++Candidate)
				{
					if (Candidate == SegClassSky || Candidate == SegClassGround)
					{
						continue;
					}
					if (CharacterStencilIds.FindKey(Candidate))
					{
						continue;
					}
					if (SceneStencilIds.FindKey(Candidate))
					{
						continue;
					}
					StencilId = Candidate;
					break;
				}
			}
		}

		SceneStencilIds.Add(Key, StencilId);
		ApplyStencilToActor(Actor, StencilId);
	}

	// Re-apply each spawned character's stencil id (and propagate it to any
	// child/attached actors that have spawned since the character was created,
	// e.g. ChildActorComponent spawns that get created on BeginPlay). This
	// guarantees the entire character — body + gear + weapons — shares one id
	// in the seg mask by the time the next capture runs.
	for (const TPair<FString, TWeakObjectPtr<ACharacter>>& Pair : SpawnedCharacters)
	{
		ACharacter* Character = Pair.Value.Get();
		if (!Character)
		{
			continue;
		}
		if (const int32* StencilId = CharacterStencilIds.Find(Pair.Key))
		{
			ApplyStencilToActor(Character, *StencilId);
		}
	}
}

void UUEBridgeEngineSubsystem::ApplyStencilToActor(AActor* Actor, int32 StencilId)
{
	if (!Actor || StencilId <= 0 || StencilId > 255)
	{
		return;
	}

	// Walk the actor + every actor that "belongs" to it (attach children,
	// ChildActorComponent spawns, owner-chain descendants) and stamp the same
	// stencil on every primitive in that tree. Blueprints like swat_guy_BP
	// expose multiple child actors for weapons/gear; without this they each
	// take a separate stencil id and the character shows up as a smear of
	// adjacent ids in the seg mask.
	TArray<AActor*> Visited;
	TArray<AActor*> Stack;
	Stack.Add(Actor);
	while (Stack.Num() > 0)
	{
		AActor* Current = Stack.Pop();
		if (!Current || Visited.Contains(Current))
		{
			continue;
		}
		Visited.Add(Current);

		TInlineComponentArray<UPrimitiveComponent*> PrimitiveComponents;
		Current->GetComponents(PrimitiveComponents);
		for (UPrimitiveComponent* Primitive : PrimitiveComponents)
		{
			if (!Primitive)
			{
				continue;
			}
			Primitive->SetRenderCustomDepth(true);
			Primitive->SetCustomDepthStencilValue(StencilId);
		}

		// Standard "attached" actors (SetAttachParent / AttachToComponent).
		TArray<AActor*> Attached;
		Current->GetAttachedActors(Attached, /*bResetArray=*/true, /*bRecursivelyIncludeAttachedActors=*/false);
		for (AActor* Child : Attached)
		{
			if (Child && !Visited.Contains(Child))
			{
				Stack.Add(Child);
			}
		}

		// ChildActorComponent spawns its inner actor on construction; those
		// child actors do not always show up in GetAttachedActors, so query
		// them explicitly.
		TInlineComponentArray<UChildActorComponent*> ChildActorComponents;
		Current->GetComponents(ChildActorComponents);
		for (UChildActorComponent* ChildComp : ChildActorComponents)
		{
			if (!ChildComp)
			{
				continue;
			}
			if (AActor* ChildActor = ChildComp->GetChildActor())
			{
				if (!Visited.Contains(ChildActor))
				{
					Stack.Add(ChildActor);
				}
			}
		}
	}

	// Belt-and-suspenders: walk every actor in the world whose owner-chain
	// terminates at Actor, in case some attachment was set up via owner-only
	// (no attach parent and no ChildActorComponent).
	if (UWorld* World = Actor->GetWorld())
	{
		for (TActorIterator<AActor> It(World); It; ++It)
		{
			AActor* Candidate = *It;
			if (!Candidate || Visited.Contains(Candidate))
			{
				continue;
			}
			AActor* Owner = Candidate->GetOwner();
			while (Owner)
			{
				if (Owner == Actor)
				{
					TInlineComponentArray<UPrimitiveComponent*> Prims;
					Candidate->GetComponents(Prims);
					for (UPrimitiveComponent* P : Prims)
					{
						if (P)
						{
							P->SetRenderCustomDepth(true);
							P->SetCustomDepthStencilValue(StencilId);
						}
					}
					Visited.Add(Candidate);
					break;
				}
				Owner = Owner->GetOwner();
			}
		}
	}
}

FString UUEBridgeEngineSubsystem::BuildSceneActorKey(const AActor* Actor) const
{
	if (!Actor)
	{
		return TEXT("scene/none");
	}

#if WITH_EDITOR
	return FString::Printf(TEXT("scene/%s"), *Actor->GetActorLabel());
#else
	return FString::Printf(TEXT("scene/%s"), *Actor->GetName());
#endif
}

bool UUEBridgeEngineSubsystem::IsSupportedGameWorld(const UWorld* World) const
{
	if (!World)
	{
		return false;
	}

	return World->WorldType == EWorldType::PIE || World->WorldType == EWorldType::Game;
}
