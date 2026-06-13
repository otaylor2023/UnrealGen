#pragma once

#include "CoreMinimal.h"
#include "UObject/ObjectKey.h"
#include "Subsystems/EngineSubsystem.h"
#include "Tickable.h"
#include "UEBridgeEngineSubsystem.generated.h"

class ACharacter;
class AActor;
class FJsonObject;
class FSocket;
class UPrimitiveComponent;
class UWorld;

UCLASS()
class UUEBridgeEngineSubsystem : public UEngineSubsystem, public FTickableGameObject
{
	GENERATED_BODY()

public:
	virtual void Initialize(FSubsystemCollectionBase& Collection) override;
	virtual void Deinitialize() override;

	virtual void Tick(float DeltaTime) override;
	virtual TStatId GetStatId() const override;
	virtual bool IsTickable() const override { return bTickEnabled; }
	virtual bool IsTickableInEditor() const override { return true; }
	virtual UWorld* GetTickableGameObjectWorld() const override { return nullptr; }

private:
	struct FClientState
	{
		FSocket* Socket = nullptr;
		TArray<uint8> RecvBuffer;
	};

	void StopServer();
	void PollListen();
	void PollClients();
	void HandlePostWorldInitialization(UWorld* World, const UWorld::InitializationValues IVS);
	void HandleWorldCleanup(UWorld* World, bool bSessionEnded, bool bCleanupResources);
	void HandleWorldBeginPlay(UWorld& World);
	void ProcessLine(FClientState& Client, FStringView Line);
	void SendJsonLine(FSocket* ClientSocket, const TSharedPtr<FJsonObject>& Payload) const;
	UWorld* GetActivePlayWorld() const;
	ACharacter* FindCharacterById(const FString& CharacterId);
	ACharacter* SpawnCharacterWithId(
		UWorld* World,
		const FString& CharacterId,
		const FVector& Location,
		const FString& BlueprintPath,
		const FString& MeshPath,
		float YawDegrees,
		float UniformScale,
		FString& OutError);
	int32 GetOrAssignStencilId(const FString& CharacterId);
	void AssignSceneStencilIds(UWorld* World);
	void ApplyStencilToActor(AActor* Actor, int32 StencilId);
	FString BuildSceneActorKey(const AActor* Actor) const;
	void CleanupStaleCharacterEntries();
	bool IsSupportedGameWorld(const UWorld* World) const;

	bool bTickEnabled = false;
	FSocket* ListenSocket = nullptr;
	TArray<TUniquePtr<FClientState>> Clients;
	TMap<FString, TWeakObjectPtr<ACharacter>> SpawnedCharacters;
	TMap<FString, int32> CharacterStencilIds;
	TMap<FString, int32> SceneStencilIds;
	int32 NextStencilId = 1;
	TMap<FObjectKey, FDelegateHandle> WorldBeginPlayHandles;
	FDelegateHandle WorldInitHandle;
	FDelegateHandle WorldCleanupHandle;
};
