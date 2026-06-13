// Copyright Epic Games, Inc. All Rights Reserved.

#include "UE_Bridge.h"

#include "Engine/Engine.h"
#include "Misc/CoreDelegates.h"
#include "UEBridgeEngineSubsystem.h"

#define LOCTEXT_NAMESPACE "FUE_BridgeModule"

static void EnsureUEBridgeSubsystem()
{
	if (!GEngine)
	{
		return;
	}
	GEngine->GetEngineSubsystem<UUEBridgeEngineSubsystem>();
}

void FUE_BridgeModule::StartupModule()
{
	// If this module loads after OnPostEngineInit has already fired (common with Default loading phase),
	// registering only that delegate would never create the subsystem — TCP would never listen.
	EnsureUEBridgeSubsystem();

	PostEngineInitHandle = FCoreDelegates::OnPostEngineInit.AddLambda([]()
	{
		EnsureUEBridgeSubsystem();
	});
}

void FUE_BridgeModule::ShutdownModule()
{
	if (PostEngineInitHandle.IsValid())
	{
		FCoreDelegates::OnPostEngineInit.Remove(PostEngineInitHandle);
		PostEngineInitHandle.Reset();
	}
}

#undef LOCTEXT_NAMESPACE
	
IMPLEMENT_MODULE(FUE_BridgeModule, UE_Bridge)