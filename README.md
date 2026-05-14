1. Run verifier service
```
# Use external CUDA_VISIBLE_DEVICES as needed.
python server.py
```

2. Train policy model
```
bash RemoteZero_DAPO.sh
# or
bash RemoteZero_SelfEvolution.sh
```

3. Output format and reward notes
```
# Format reward accepts both:
<think>...</think><answer>...</answer>
# and
<thinking>...</thinking><answer>...</answer>

# self_verify_reward:
# final_reward = verify_score - area_penalty_weight * max(0, area_ratio - area_penalty_threshold)
# then clipped at >= 0
```

4. Optional training trace
```
# Off by default.
# Enable trace recording for GRPO reward-time inference/crop/verify steps:
REMOTEZERO_TRACE_ENABLE=1 \
REMOTEZERO_TRACE_DIR=outputs/remotezero_train_trace \
REMOTEZERO_TRACE_SAMPLE_RATE=0.05 \
REMOTEZERO_TRACE_MAX_RECORDS=200 \
bash RemoteZero_SelfEvolution.sh

# If REMOTEZERO_TRACE_ENABLE=1 and REMOTEZERO_TRACE_SAMPLE_RATE is omitted,
# the sample rate defaults to 1.0.
```
