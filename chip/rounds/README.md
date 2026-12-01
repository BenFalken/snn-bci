# Superseded devkit bundles

Bundles for networks that were later replaced; the final ones are one folder up (`make_deploy_bundle_audio.sh`,
`make_deploy_bundle_motor_soft.sh`, `make_deploy_bundle_jenkins_soft.sh`, `make_deploy_bundle_speech_s3.sh`).

| Bundle | Networks | Replaced by |
|---|---|---|
| `make_deploy_bundle.sh` | every Speck SNN as first deployed (speech V2+C, audio P5, motor II hard reset) | the per-experiment bundles |
| `make_deploy_bundle_fine.sh` | audio FT1 (4 ms spikes, hard reset), 23-word cohort | FS3, then the 20-word retrain |
| `make_deploy_bundle_fine_soft.sh` | audio FS3 (soft reset), 23-word cohort | the 20-word retrain (`make_deploy_bundle_audio.sh`) |
| `make_deploy_bundle_jenkins_val.sh` | motor II, hard reset, validation-selected | soft reset (`make_deploy_bundle_jenkins_soft.sh`) |
