// Generated from data/live_tuning.json by tools/live_tuning_gen.py. Do not edit.
#pragma once
namespace basalt::models::qwen4exp::serve {
inline constexpr int kLivePollMs = 500;
inline constexpr int kLiveMaxBytes = 1024;
inline constexpr int kLiveAggressionMin = 0;
inline constexpr int kLiveAggressionMax = 100;
inline constexpr int kLiveAggressionDefault = 50;
inline constexpr float kLivePriceStep = 0.015f;
inline constexpr int kLiveMoeCfgMin = 0;
inline constexpr int kLiveMoeCfgMax = 5;
inline constexpr int kLiveHc2ctaMin = 0;
inline constexpr int kLiveHc2ctaMax = 2;
inline constexpr int kLiveMidDbMin = 0;
inline constexpr int kLiveMidDbMax = 3;
inline constexpr int kLivePromptSpreadMin = 0;
inline constexpr int kLivePromptSpreadMax = 1;
inline constexpr int kLiveSpecDynamicWidthMin = 0;
inline constexpr int kLiveSpecDynamicWidthMax = 1;
inline constexpr int kLiveExpertPredictMin = 0;
inline constexpr int kLiveExpertPredictMax = 1;
inline constexpr int kLiveDecodeBusPercentMin = 0;
inline constexpr int kLiveDecodeBusPercentMax = 100;
inline constexpr int kLiveAdaptDecayMin = 0;
inline constexpr int kLiveAdaptDecayMax = 1;
inline constexpr int kLiveAdaptEveryMin = 1;
inline constexpr int kLiveAdaptEveryMax = 64;
inline constexpr int kLiveAdaptSwapsMin = 1;
inline constexpr int kLiveAdaptSwapsMax = 512;
inline constexpr int kLiveDecodeCpuShareMin = 0;
inline constexpr int kLiveDecodeCpuShareMax = 1;
inline constexpr float kLiveCumScaleMin = 0.05;
inline constexpr int kLiveCumScaleMax = 8;
inline constexpr int kLivePromptFloorRowsMin = 1;
inline constexpr int kLivePromptFloorRowsMax = 8192;
inline constexpr int kLiveFloorBindMin = 0;
inline constexpr int kLiveFloorBindMax = 1;
inline constexpr int kLiveExpertProfileSaveMin = 1;
inline constexpr int kLiveExpertProfileSaveMax = 512;
inline constexpr int kLiveExpertProfileSaveEveryMin = 0;
inline constexpr int kLiveExpertProfileSaveEveryMax = 10080;
}  // namespace basalt::models::qwen4exp::serve
