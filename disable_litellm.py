import os

# Disable LiteLLM proxy & logging
os.environ["LITELLM_PROXY"] = "false"
os.environ["LITELLM_LOG"] = "ERROR"
os.environ["LITELLM_DISABLE_TELEMETRY"] = "true"
os.environ["LITELLM_MODE"] = "DIRECT"
