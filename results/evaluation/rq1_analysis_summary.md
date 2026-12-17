# RQ1 Analysis Summary

Means include 95% t-based confidence intervals. Paired tests compare the same paper's expert and layperson summaries.

## Means by model and audience level

| model | level | metric | n | mean | 95% CI |
|---|---|---|---:|---:|---|
| deepseek-v4-flash | expert | FKGL | 602 | 15.5919 | [15.3327, 15.8512] |
| deepseek-v4-flash | expert | TTR | 602 | 0.5330 | [0.5270, 0.5390] |
| deepseek-v4-flash | expert | BERTScore F1 | 602 | 0.2409 | [0.2289, 0.2529] |
| deepseek-v4-flash | expert | Entity recall | 602 | 0.0784 | [0.0695, 0.0873] |
| deepseek-v4-flash | expert | Word count | 602 | 476.6429 | [469.6335, 483.6523] |
| deepseek-v4-flash | expert | QAEval | 602 | 0.8706 | [0.8537, 0.8875] |
| deepseek-v4-flash | expert | GEval | 602 | 0.9348 | [0.9227, 0.9470] |
| deepseek-v4-flash | undergraduate | FKGL | 602 | 14.6401 | [14.4940, 14.7862] |
| deepseek-v4-flash | undergraduate | TTR | 602 | 0.5870 | [0.5830, 0.5909] |
| deepseek-v4-flash | undergraduate | BERTScore F1 | 602 | 0.2237 | [0.2110, 0.2364] |
| deepseek-v4-flash | undergraduate | Entity recall | 602 | 0.0611 | [0.0540, 0.0682] |
| deepseek-v4-flash | undergraduate | Word count | 602 | 354.9352 | [350.7230, 359.1474] |
| deepseek-v4-flash | undergraduate | QAEval | 602 | 0.5666 | [0.5488, 0.5844] |
| deepseek-v4-flash | undergraduate | GEval | 602 | 0.8934 | [0.8827, 0.9042] |
| deepseek-v4-flash | layperson | FKGL | 602 | 10.3627 | [10.2401, 10.4852] |
| deepseek-v4-flash | layperson | TTR | 602 | 0.6348 | [0.6318, 0.6377] |
| deepseek-v4-flash | layperson | BERTScore F1 | 602 | 0.0995 | [0.0885, 0.1104] |
| deepseek-v4-flash | layperson | Entity recall | 602 | 0.0218 | [0.0179, 0.0258] |
| deepseek-v4-flash | layperson | Word count | 602 | 234.7126 | [232.1154, 237.3099] |
| deepseek-v4-flash | layperson | QAEval | 602 | 0.2777 | [0.2635, 0.2920] |
| deepseek-v4-flash | layperson | GEval | 602 | 0.8602 | [0.8487, 0.8718] |
| kimi-k3 | expert | FKGL | 602 | 15.7087 | [15.4117, 16.0056] |
| kimi-k3 | expert | TTR | 602 | 0.5554 | [0.5499, 0.5610] |
| kimi-k3 | expert | BERTScore F1 | 602 | 0.2211 | [0.2102, 0.2320] |
| kimi-k3 | expert | Entity recall | 602 | 0.0669 | [0.0589, 0.0750] |
| kimi-k3 | expert | Word count | 602 | 489.8821 | [482.5420, 497.2221] |
| kimi-k3 | expert | QAEval | 602 | 0.8799 | [0.8630, 0.8968] |
| kimi-k3 | expert | GEval | 602 | 0.9398 | [0.9280, 0.9515] |
| kimi-k3 | undergraduate | FKGL | 602 | 15.3106 | [15.1612, 15.4601] |
| kimi-k3 | undergraduate | TTR | 602 | 0.6044 | [0.6009, 0.6079] |
| kimi-k3 | undergraduate | BERTScore F1 | 602 | 0.2180 | [0.2060, 0.2300] |
| kimi-k3 | undergraduate | Entity recall | 602 | 0.0690 | [0.0611, 0.0770] |
| kimi-k3 | undergraduate | Word count | 602 | 359.4502 | [355.6474, 363.2530] |
| kimi-k3 | undergraduate | QAEval | 602 | 0.6596 | [0.6416, 0.6777] |
| kimi-k3 | undergraduate | GEval | 602 | 0.9135 | [0.9030, 0.9240] |
| kimi-k3 | layperson | FKGL | 602 | 10.1144 | [9.9908, 10.2380] |
| kimi-k3 | layperson | TTR | 602 | 0.6481 | [0.6452, 0.6510] |
| kimi-k3 | layperson | BERTScore F1 | 602 | 0.0933 | [0.0828, 0.1038] |
| kimi-k3 | layperson | Entity recall | 602 | 0.0276 | [0.0228, 0.0325] |
| kimi-k3 | layperson | Word count | 602 | 240.4186 | [237.7399, 243.0973] |
| kimi-k3 | layperson | QAEval | 602 | 0.3254 | [0.3103, 0.3406] |
| kimi-k3 | layperson | GEval | 602 | 0.8819 | [0.8709, 0.8929] |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | expert | FKGL | 602 | 24.8461 | [13.3935, 36.2986] |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | expert | TTR | 602 | 0.3867 | [0.3737, 0.3996] |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | expert | BERTScore F1 | 602 | 0.2569 | [0.2427, 0.2710] |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | expert | Entity recall | 602 | 0.0601 | [0.0535, 0.0668] |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | expert | Word count | 602 | 578.4169 | [537.5911, 619.2428] |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | expert | QAEval | 602 | 0.4997 | [0.4777, 0.5216] |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | expert | GEval | 602 | 0.7284 | [0.7086, 0.7483] |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | undergraduate | FKGL | 602 | 18.2566 | [15.8088, 20.7043] |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | undergraduate | TTR | 602 | 0.4005 | [0.3887, 0.4123] |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | undergraduate | BERTScore F1 | 602 | 0.2411 | [0.2271, 0.2552] |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | undergraduate | Entity recall | 602 | 0.0607 | [0.0537, 0.0678] |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | undergraduate | Word count | 602 | 479.1063 | [441.6575, 516.5551] |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | undergraduate | QAEval | 602 | 0.3400 | [0.3230, 0.3571] |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | undergraduate | GEval | 602 | 0.6680 | [0.6503, 0.6857] |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | layperson | FKGL | 602 | 18.6715 | [9.2676, 28.0755] |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | layperson | TTR | 602 | 0.4240 | [0.4108, 0.4373] |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | layperson | BERTScore F1 | 602 | 0.0951 | [0.0835, 0.1067] |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | layperson | Entity recall | 602 | 0.0295 | [0.0245, 0.0344] |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | layperson | Word count | 602 | 479.0365 | [433.0687, 525.0044] |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | layperson | QAEval | 602 | 0.1090 | [0.0998, 0.1181] |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | layperson | GEval | 602 | 0.5757 | [0.5545, 0.5969] |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | expert | FKGL | 602 | 17.2614 | [17.0409, 17.4818] |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | expert | TTR | 602 | 0.5124 | [0.5063, 0.5184] |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | expert | BERTScore F1 | 602 | 0.2838 | [0.2705, 0.2972] |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | expert | Entity recall | 602 | 0.0711 | [0.0633, 0.0789] |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | expert | Word count | 602 | 331.4468 | [320.5864, 342.3073] |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | expert | QAEval | 602 | 0.6380 | [0.6169, 0.6592] |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | expert | GEval | 602 | 0.8391 | [0.8264, 0.8517] |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | undergraduate | FKGL | 602 | 13.7347 | [13.5282, 13.9412] |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | undergraduate | TTR | 602 | 0.4953 | [0.4905, 0.5001] |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | undergraduate | BERTScore F1 | 602 | 0.2350 | [0.2221, 0.2479] |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | undergraduate | Entity recall | 602 | 0.0616 | [0.0540, 0.0692] |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | undergraduate | Word count | 602 | 329.0266 | [319.4392, 338.6139] |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | undergraduate | QAEval | 602 | 0.4269 | [0.4098, 0.4440] |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | undergraduate | GEval | 602 | 0.7871 | [0.7755, 0.7987] |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | layperson | FKGL | 602 | 9.2245 | [9.0255, 9.4235] |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | layperson | TTR | 602 | 0.5689 | [0.5641, 0.5738] |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | layperson | BERTScore F1 | 602 | 0.0598 | [0.0493, 0.0704] |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | layperson | Entity recall | 602 | 0.0240 | [0.0194, 0.0285] |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | layperson | Word count | 602 | 235.0930 | [225.2578, 244.9283] |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | layperson | QAEval | 602 | 0.1365 | [0.1260, 0.1471] |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | layperson | GEval | 602 | 0.7187 | [0.7024, 0.7350] |

## Expert vs layperson paired tests

| model | metric | n | Wilcoxon p | Cohen's d |
|---|---|---:|---:|---:|
| deepseek-v4-flash | FKGL | 602 | 3.86761e-95 | 1.4855 |
| deepseek-v4-flash | TTR | 602 | 4.47228e-91 | -1.5607 |
| deepseek-v4-flash | BERTScore F1 | 602 | 1.3756e-95 | 1.7086 |
| deepseek-v4-flash | Entity recall | 602 | 2.13168e-44 | 0.5536 |
| deepseek-v4-flash | Word count | 602 | 4.39865e-100 | 3.4744 |
| deepseek-v4-flash | QAEval | 602 | 5.77674e-98 | 2.6724 |
| deepseek-v4-flash | GEval | 602 | 1.90688e-68 | 0.8077 |
| kimi-k3 | FKGL | 602 | 2.55801e-92 | 1.3471 |
| kimi-k3 | TTR | 602 | 1.38045e-92 | -1.3115 |
| kimi-k3 | BERTScore F1 | 602 | 5.13496e-94 | 1.5526 |
| kimi-k3 | Entity recall | 602 | 3.17437e-29 | 0.4313 |
| kimi-k3 | Word count | 602 | 2.14926e-99 | 2.9782 |
| kimi-k3 | QAEval | 602 | 5.4354e-96 | 2.3405 |
| kimi-k3 | GEval | 602 | 4.77622e-58 | 0.6741 |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | FKGL | 602 | 9.66848e-90 | 0.0347 |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | TTR | 602 | 5.60166e-19 | -0.2377 |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | BERTScore F1 | 602 | 9.36274e-95 | 1.6605 |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | Entity recall | 602 | 1.08486e-23 | 0.3971 |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | Word count | 602 | 2.39929e-45 | 0.2007 |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | QAEval | 602 | 1.3682e-88 | 1.4739 |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | GEval | 602 | 9.0428e-41 | 0.6038 |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | FKGL | 602 | 1.86338e-99 | 3.3076 |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | TTR | 602 | 1.29912e-51 | -0.7473 |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | BERTScore F1 | 602 | 3.06435e-99 | 2.4611 |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | Entity recall | 602 | 1.90358e-43 | 0.5661 |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | Word count | 602 | 2.43495e-80 | 1.1227 |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | QAEval | 602 | 2.59121e-95 | 1.9486 |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | GEval | 602 | 5.80322e-39 | 0.6076 |

## Subcategory BERTScore results

See `rq1_analysis.csv` for subcategory means and confidence intervals.
