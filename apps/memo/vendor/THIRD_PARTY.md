# Third-party: MIT MeMo reference implementation

| Field | Value |
|-------|--------|
| Upstream | https://github.com/arunv3rma/MeMo |
| Commit | `a679d322cf7723185f14603a67595bf0bdf98c69` |
| License | MIT (see `memo-upstream/LICENSE`) |

This directory vendors a snapshot of the official repo. `memo_lab` imports:

- `data_synthesis_pipeline/` — reflection QA synthesis prompts and step scripts (§4.1)
- `sft_training/sft_lora_pipeline.py` — Memory model LoRA SFT (§4.2)
- `evaluation_pipeline/general_eval_prompt_utils.py` — Executive prompts (§4.4)
- `data_synthesis_pipeline/model_utils.py` — Memory query prompt for EM→MEM turns

Local patches: `../vendor_patches/third_party_api_client.py` (OpenAI-compatible Generator).