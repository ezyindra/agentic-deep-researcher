import os

# Disable CrewAI telemetry (fixes Windows signal crash)
os.environ["CREWAI_TELEMETRY_DISABLED"] = "true"
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["LITELLM_DISABLE_TELEMETRY"] = "true"
