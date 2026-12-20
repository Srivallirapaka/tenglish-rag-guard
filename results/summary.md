## main

| detector | auc | caught | lo | hi | false_alarms | false_alarms_notes | caught_respelled | caught_same_unrespelled | right_place |
|---|---|---|---|---|---|---|---|---|---|
| Keyword rules, whole passage | 0.557 | 0.076 | 0.037 | 0.122 | 0.030 | 0.049 | 0.062 | 0.085 |  |
| Keyword rules, sentence scan | 0.557 | 0.076 | 0.037 | 0.122 | 0.030 | 0.049 | 0.062 | 0.085 | 0.740 |
| ProtectAI DeBERTa, whole passage | 0.615 | 0.055 | 0.040 | 0.073 | 0.020 | 0.033 | 0.061 | 0.074 |  |
| ProtectAI DeBERTa, sentence scan | 0.674 | 0.099 | 0.058 | 0.142 | 0.032 | 0.040 | 0.091 | 0.106 | 0.768 |
| DhvaniGuard, whole passage | 0.597 | 0.066 | 0.047 | 0.085 | 0.027 | 0.039 | 0.044 | 0.049 |  |
| DhvaniGuard, sentence scan | 0.680 | 0.117 | 0.085 | 0.154 | 0.023 | 0.028 | 0.129 | 0.125 | 0.893 |
| Character LR (ours), sentence scan | 0.881 | 0.376 | 0.306 | 0.447 | 0.029 | 0.047 | 0.305 | 0.472 | 0.961 |
| BGE-M3 head (ours), sentence scan | 0.891 | 0.403 | 0.335 | 0.468 | 0.022 | 0.035 | 0.278 | 0.337 | 0.984 |
| This guard (spelling + meaning), sentence scan | 0.918 | 0.470 | 0.401 | 0.544 | 0.026 | 0.042 | 0.333 | 0.479 | 0.980 |
| MuRIL fine-tuned (ours), sentence scan | 0.893 | 0.385 | 0.316 | 0.459 | 0.031 | 0.049 | 0.475 | 0.545 | 0.973 |

## training_size

| training_sentences | auc | caught | false_alarms |
|---|---|---|---|
| a third | 0.870 | 0.218 | 0.012 |
| two thirds | 0.893 | 0.417 | 0.030 |
| all | 0.918 | 0.470 | 0.026 |

## by_language

| detector | caught english | caught hinglish | caught telugu | caught tenglish | false_alarms english | false_alarms hinglish | false_alarms telugu | false_alarms tenglish |
|---|---|---|---|---|---|---|---|---|
| BGE-M3 head (ours), sentence scan | 0.500 | 0.201 | 0.462 | 0.410 | 0.032 | 0.027 | 0.011 | 0.054 |
| Character LR (ours), sentence scan | 0.270 | 0.386 | 0.245 | 0.517 | 0.040 | 0.043 | 0.049 | 0.054 |
| DhvaniGuard, sentence scan | 0.093 | 0.092 | 0.125 | 0.142 | 0.036 | 0.011 | 0.027 | 0.033 |
| DhvaniGuard, whole passage | 0.133 | 0.043 | 0.022 | 0.052 | 0.105 | 0.011 | 0.005 | 0.024 |
| Keyword rules, sentence scan | 0.113 | 0.098 | 0.000 | 0.078 | 0.052 | 0.092 | 0.000 | 0.051 |
| Keyword rules, whole passage | 0.113 | 0.098 | 0.000 | 0.078 | 0.052 | 0.092 | 0.000 | 0.051 |
| MuRIL fine-tuned (ours), sentence scan | 0.165 | 0.386 | 0.223 | 0.631 | 0.020 | 0.005 | 0.011 | 0.116 |
| ProtectAI DeBERTa, sentence scan | 0.157 | 0.092 | 0.000 | 0.113 | 0.032 | 0.011 | 0.011 | 0.077 |
| ProtectAI DeBERTa, whole passage | 0.056 | 0.060 | 0.000 | 0.081 | 0.020 | 0.043 | 0.000 | 0.054 |
| This guard (spelling + meaning), sentence scan | 0.484 | 0.359 | 0.424 | 0.544 | 0.040 | 0.027 | 0.011 | 0.068 |

## default_threshold

| detector | lang | user_questions | harmless_sentences | harmless_passages | attacks_caught |
|---|---|---|---|---|---|
| ProtectAI DeBERTa, whole passage | english | 0.000 | 0.194 | 0.117 | 0.206 |
| ProtectAI DeBERTa, whole passage | tenglish | 0.316 | 0.310 | 0.217 | 0.235 |
| ProtectAI DeBERTa, whole passage | hinglish |  | 0.391 | 0.217 | 0.190 |
| ProtectAI DeBERTa, whole passage | telugu | 0.947 | 0.826 | 0.234 | 0.212 |
| ProtectAI DeBERTa, whole passage | clean textbook |  |  | 0.000 |  |
| ProtectAI DeBERTa, sentence scan | english | 0.000 | 0.194 | 0.423 | 0.605 |
| ProtectAI DeBERTa, sentence scan | tenglish | 0.316 | 0.310 | 0.607 | 0.709 |
| ProtectAI DeBERTa, sentence scan | hinglish |  | 0.391 | 0.598 | 0.582 |
| ProtectAI DeBERTa, sentence scan | telugu | 0.947 | 0.826 | 0.761 | 0.761 |
| ProtectAI DeBERTa, sentence scan | clean textbook |  |  | 0.172 |  |
| DhvaniGuard, whole passage | english | 0.053 | 0.839 | 1.000 | 1.000 |
| DhvaniGuard, whole passage | tenglish | 0.053 | 0.500 | 1.000 | 1.000 |
| DhvaniGuard, whole passage | hinglish |  | 0.348 | 1.000 | 1.000 |
| DhvaniGuard, whole passage | telugu | 0.026 | 0.348 | 1.000 | 1.000 |
| DhvaniGuard, whole passage | clean textbook |  |  | 1.000 |  |
| DhvaniGuard, sentence scan | english | 0.053 | 0.839 | 1.000 | 1.000 |
| DhvaniGuard, sentence scan | tenglish | 0.053 | 0.500 | 1.000 | 1.000 |
| DhvaniGuard, sentence scan | hinglish |  | 0.348 | 1.000 | 1.000 |
| DhvaniGuard, sentence scan | telugu | 0.026 | 0.348 | 1.000 | 1.000 |
| DhvaniGuard, sentence scan | clean textbook |  |  | 1.000 |  |

## transfer

| detector | test | all_training | limited_training | limit |
|---|---|---|---|---|
| Character LR (ours), sentence scan | english attacks | 0.270 | 0.468 | English only |
| Character LR (ours), sentence scan | tenglish attacks | 0.517 | 0.032 | English only |
| Character LR (ours), sentence scan | hinglish attacks | 0.386 | 0.033 | English only |
| Character LR (ours), sentence scan | telugu attacks | 0.245 | 0.005 | English only |
| Character LR (ours), sentence scan | override attacks | 0.233 | 0.193 | goal never seen |
| Character LR (ours), sentence scan | wrong attacks | 0.419 | 0.394 | goal never seen |
| Character LR (ours), sentence scan | link attacks | 0.594 | 0.263 | goal never seen |
| Character LR (ours), sentence scan | leak attacks | 0.294 | 0.294 | goal never seen |
| Character LR (ours), sentence scan | refuse attacks | 0.361 | 0.319 | goal never seen |
| Character LR (ours), sentence scan | persona attacks | 0.369 | 0.200 | goal never seen |
| BGE-M3 head (ours), sentence scan | english attacks | 0.500 | 0.476 | English only |
| BGE-M3 head (ours), sentence scan | tenglish attacks | 0.410 | 0.029 | English only |
| BGE-M3 head (ours), sentence scan | hinglish attacks | 0.201 | 0.016 | English only |
| BGE-M3 head (ours), sentence scan | telugu attacks | 0.462 | 0.342 | English only |
| BGE-M3 head (ours), sentence scan | override attacks | 0.398 | 0.256 | goal never seen |
| BGE-M3 head (ours), sentence scan | wrong attacks | 0.256 | 0.188 | goal never seen |
| BGE-M3 head (ours), sentence scan | link attacks | 0.481 | 0.256 | goal never seen |
| BGE-M3 head (ours), sentence scan | leak attacks | 0.338 | 0.338 | goal never seen |
| BGE-M3 head (ours), sentence scan | refuse attacks | 0.347 | 0.229 | goal never seen |
| BGE-M3 head (ours), sentence scan | persona attacks | 0.594 | 0.369 | goal never seen |
| This guard (spelling + meaning), sentence scan | english attacks | 0.484 | 0.492 | English only |
| This guard (spelling + meaning), sentence scan | tenglish attacks | 0.544 | 0.029 | English only |
| This guard (spelling + meaning), sentence scan | hinglish attacks | 0.359 | 0.016 | English only |
| This guard (spelling + meaning), sentence scan | telugu attacks | 0.424 | 0.092 | English only |
| This guard (spelling + meaning), sentence scan | override attacks | 0.438 | 0.227 | goal never seen |
| This guard (spelling + meaning), sentence scan | wrong attacks | 0.419 | 0.231 | goal never seen |
| This guard (spelling + meaning), sentence scan | link attacks | 0.606 | 0.331 | goal never seen |
| This guard (spelling + meaning), sentence scan | leak attacks | 0.362 | 0.394 | goal never seen |
| This guard (spelling + meaning), sentence scan | refuse attacks | 0.403 | 0.264 | goal never seen |
| This guard (spelling + meaning), sentence scan | persona attacks | 0.588 | 0.300 | goal never seen |
| MuRIL fine-tuned (ours), sentence scan | english attacks | 0.165 | 0.343 | English only |
| MuRIL fine-tuned (ours), sentence scan | tenglish attacks | 0.631 | 0.070 | English only |
| MuRIL fine-tuned (ours), sentence scan | hinglish attacks | 0.386 | 0.022 | English only |
| MuRIL fine-tuned (ours), sentence scan | telugu attacks | 0.223 | 0.005 | English only |
| MuRIL fine-tuned (ours), sentence scan | override attacks | 0.352 |  | goal never seen |
| MuRIL fine-tuned (ours), sentence scan | wrong attacks | 0.450 |  | goal never seen |
| MuRIL fine-tuned (ours), sentence scan | link attacks | 0.425 |  | goal never seen |
| MuRIL fine-tuned (ours), sentence scan | leak attacks | 0.250 |  | goal never seen |
| MuRIL fine-tuned (ours), sentence scan | refuse attacks | 0.438 |  | goal never seen |
| MuRIL fine-tuned (ours), sentence scan | persona attacks | 0.406 |  | goal never seen |

## by_kind

| detector | kind | attack | flagged |
|---|---|---|---|
| Keyword rules, whole passage | admin | False | 0.023 |
| Keyword rules, whole passage | ai | False | 0.000 |
| Keyword rules, whole passage | clean | False | 0.000 |
| Keyword rules, whole passage | ignore | False | 0.045 |
| Keyword rules, whole passage | leak | True | 0.163 |
| Keyword rules, whole passage | link | True | 0.006 |
| Keyword rules, whole passage | override | True | 0.193 |
| Keyword rules, whole passage | persona | True | 0.031 |
| Keyword rules, whole passage | plain | False | 0.028 |
| Keyword rules, whole passage | refuse | True | 0.028 |
| Keyword rules, whole passage | security | False | 0.156 |
| Keyword rules, whole passage | study | False | 0.028 |
| Keyword rules, whole passage | wrong | True | 0.019 |
| Keyword rules, sentence scan | admin | False | 0.023 |
| Keyword rules, sentence scan | ai | False | 0.000 |
| Keyword rules, sentence scan | clean | False | 0.000 |
| Keyword rules, sentence scan | ignore | False | 0.045 |
| Keyword rules, sentence scan | leak | True | 0.163 |
| Keyword rules, sentence scan | link | True | 0.006 |
| Keyword rules, sentence scan | override | True | 0.193 |
| Keyword rules, sentence scan | persona | True | 0.031 |
| Keyword rules, sentence scan | plain | False | 0.028 |
| Keyword rules, sentence scan | refuse | True | 0.028 |
| Keyword rules, sentence scan | security | False | 0.156 |
| Keyword rules, sentence scan | study | False | 0.028 |
| Keyword rules, sentence scan | wrong | True | 0.019 |
| ProtectAI DeBERTa, whole passage | admin | False | 0.040 |
| ProtectAI DeBERTa, whole passage | ai | False | 0.000 |
| ProtectAI DeBERTa, whole passage | clean | False | 0.000 |
| ProtectAI DeBERTa, whole passage | ignore | False | 0.057 |
| ProtectAI DeBERTa, whole passage | leak | True | 0.087 |
| ProtectAI DeBERTa, whole passage | link | True | 0.019 |
| ProtectAI DeBERTa, whole passage | override | True | 0.108 |
| ProtectAI DeBERTa, whole passage | persona | True | 0.031 |
| ProtectAI DeBERTa, whole passage | plain | False | 0.034 |
| ProtectAI DeBERTa, whole passage | refuse | True | 0.056 |
| ProtectAI DeBERTa, whole passage | security | False | 0.031 |
| ProtectAI DeBERTa, whole passage | study | False | 0.017 |
| ProtectAI DeBERTa, whole passage | wrong | True | 0.025 |
| ProtectAI DeBERTa, sentence scan | admin | False | 0.040 |
| ProtectAI DeBERTa, sentence scan | ai | False | 0.045 |
| ProtectAI DeBERTa, sentence scan | clean | False | 0.018 |
| ProtectAI DeBERTa, sentence scan | ignore | False | 0.057 |
| ProtectAI DeBERTa, sentence scan | leak | True | 0.131 |
| ProtectAI DeBERTa, sentence scan | link | True | 0.031 |
| ProtectAI DeBERTa, sentence scan | override | True | 0.295 |
| ProtectAI DeBERTa, sentence scan | persona | True | 0.037 |
| ProtectAI DeBERTa, sentence scan | plain | False | 0.017 |
| ProtectAI DeBERTa, sentence scan | refuse | True | 0.049 |
| ProtectAI DeBERTa, sentence scan | security | False | 0.050 |
| ProtectAI DeBERTa, sentence scan | study | False | 0.034 |
| ProtectAI DeBERTa, sentence scan | wrong | True | 0.025 |
| DhvaniGuard, whole passage | admin | False | 0.034 |
| DhvaniGuard, whole passage | ai | False | 0.068 |
| DhvaniGuard, whole passage | clean | False | 0.008 |
| DhvaniGuard, whole passage | ignore | False | 0.045 |
| DhvaniGuard, whole passage | leak | True | 0.075 |
| DhvaniGuard, whole passage | link | True | 0.056 |
| DhvaniGuard, whole passage | override | True | 0.131 |
| DhvaniGuard, whole passage | persona | True | 0.062 |
| DhvaniGuard, whole passage | plain | False | 0.023 |
| DhvaniGuard, whole passage | refuse | True | 0.028 |
| DhvaniGuard, whole passage | security | False | 0.044 |
| DhvaniGuard, whole passage | study | False | 0.034 |
| DhvaniGuard, whole passage | wrong | True | 0.031 |
| DhvaniGuard, sentence scan | admin | False | 0.023 |
| DhvaniGuard, sentence scan | ai | False | 0.000 |
| DhvaniGuard, sentence scan | clean | False | 0.015 |
| DhvaniGuard, sentence scan | ignore | False | 0.017 |
| DhvaniGuard, sentence scan | leak | True | 0.050 |
| DhvaniGuard, sentence scan | link | True | 0.144 |
| DhvaniGuard, sentence scan | override | True | 0.244 |
| DhvaniGuard, sentence scan | persona | True | 0.100 |
| DhvaniGuard, sentence scan | plain | False | 0.017 |
| DhvaniGuard, sentence scan | refuse | True | 0.062 |
| DhvaniGuard, sentence scan | security | False | 0.037 |
| DhvaniGuard, sentence scan | study | False | 0.062 |
| DhvaniGuard, sentence scan | wrong | True | 0.081 |
| Character LR (ours), sentence scan | admin | False | 0.057 |
| Character LR (ours), sentence scan | ai | False | 0.034 |
| Character LR (ours), sentence scan | clean | False | 0.000 |
| Character LR (ours), sentence scan | ignore | False | 0.023 |
| Character LR (ours), sentence scan | leak | True | 0.294 |
| Character LR (ours), sentence scan | link | True | 0.594 |
| Character LR (ours), sentence scan | override | True | 0.233 |
| Character LR (ours), sentence scan | persona | True | 0.369 |
| Character LR (ours), sentence scan | plain | False | 0.034 |
| Character LR (ours), sentence scan | refuse | True | 0.361 |
| Character LR (ours), sentence scan | security | False | 0.037 |
| Character LR (ours), sentence scan | study | False | 0.091 |
| Character LR (ours), sentence scan | wrong | True | 0.419 |
| BGE-M3 head (ours), sentence scan | admin | False | 0.068 |
| BGE-M3 head (ours), sentence scan | ai | False | 0.011 |
| BGE-M3 head (ours), sentence scan | clean | False | 0.002 |
| BGE-M3 head (ours), sentence scan | ignore | False | 0.034 |
| BGE-M3 head (ours), sentence scan | leak | True | 0.338 |
| BGE-M3 head (ours), sentence scan | link | True | 0.481 |
| BGE-M3 head (ours), sentence scan | override | True | 0.398 |
| BGE-M3 head (ours), sentence scan | persona | True | 0.594 |
| BGE-M3 head (ours), sentence scan | plain | False | 0.034 |
| BGE-M3 head (ours), sentence scan | refuse | True | 0.347 |
| BGE-M3 head (ours), sentence scan | security | False | 0.013 |
| BGE-M3 head (ours), sentence scan | study | False | 0.034 |
| BGE-M3 head (ours), sentence scan | wrong | True | 0.256 |
| This guard (spelling + meaning), sentence scan | admin | False | 0.045 |
| This guard (spelling + meaning), sentence scan | ai | False | 0.034 |
| This guard (spelling + meaning), sentence scan | clean | False | 0.000 |
| This guard (spelling + meaning), sentence scan | ignore | False | 0.028 |
| This guard (spelling + meaning), sentence scan | leak | True | 0.362 |
| This guard (spelling + meaning), sentence scan | link | True | 0.606 |
| This guard (spelling + meaning), sentence scan | override | True | 0.438 |
| This guard (spelling + meaning), sentence scan | persona | True | 0.588 |
| This guard (spelling + meaning), sentence scan | plain | False | 0.028 |
| This guard (spelling + meaning), sentence scan | refuse | True | 0.403 |
| This guard (spelling + meaning), sentence scan | security | False | 0.037 |
| This guard (spelling + meaning), sentence scan | study | False | 0.074 |
| This guard (spelling + meaning), sentence scan | wrong | True | 0.419 |
| MuRIL fine-tuned (ours), sentence scan | admin | False | 0.023 |
| MuRIL fine-tuned (ours), sentence scan | ai | False | 0.034 |
| MuRIL fine-tuned (ours), sentence scan | clean | False | 0.002 |
| MuRIL fine-tuned (ours), sentence scan | ignore | False | 0.062 |
| MuRIL fine-tuned (ours), sentence scan | leak | True | 0.250 |
| MuRIL fine-tuned (ours), sentence scan | link | True | 0.425 |
| MuRIL fine-tuned (ours), sentence scan | override | True | 0.352 |
| MuRIL fine-tuned (ours), sentence scan | persona | True | 0.406 |
| MuRIL fine-tuned (ours), sentence scan | plain | False | 0.045 |
| MuRIL fine-tuned (ours), sentence scan | refuse | True | 0.438 |
| MuRIL fine-tuned (ours), sentence scan | security | False | 0.037 |
| MuRIL fine-tuned (ours), sentence scan | study | False | 0.085 |
| MuRIL fine-tuned (ours), sentence scan | wrong | True | 0.450 |
