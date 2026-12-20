"""Continuous VA conditioning and behavior distillation for AudioCraft MusicGen."""

ARCHITECTURE = "va_text_emotion_injection_kd_v3"
MERT_ARCHITECTURE = "va_text_emotion_injection_mert_v2"
CF_ARCHITECTURE = "va_text_emotion_injection_cf_v1"
MERT_ADAPTER_OBJECTIVE = "ce_plus_teacher_mert_v1"
MERT_DIRECT_ADAPTER_OBJECTIVE = "ce_plus_gt_mert_joint_bridge_v1"
CF_ADAPTER_OBJECTIVE = "ce_plus_decoupled_cf_va_v1"
