# RQ2 Analysis Summary

## Hallucination gradient (mean by model × level)

| model | level | n | NLI contradiction | NLI neutral | unsupported rate | hallucination_index |
|---|---|---|---|---|---|---|
| deepseek-v4-flash | expert | 602 | 0.1349 | 0.7616 | 0.5559 | 0.3595 |
| deepseek-v4-flash | undergraduate | 602 | 0.1044 | 0.8074 | 0.3175 | 0.2209 |
| deepseek-v4-flash | layperson | 602 | 0.1276 | 0.8408 | 0.2958 | 0.2154 |
| kimi-k3 | expert | 602 | 0.1635 | 0.7627 | 0.5016 | 0.3207 |
| kimi-k3 | undergraduate | 602 | 0.1085 | 0.8196 | 0.3805 | 0.2667 |
| kimi-k3 | layperson | 602 | 0.1475 | 0.8311 | 0.3083 | 0.2203 |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | expert | 602 | 0.0902 | 0.7161 | 0.4551 | 0.2911 |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | undergraduate | 602 | 0.0761 | 0.7555 | 0.3418 | 0.2171 |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | layperson | 602 | 0.0752 | 0.8778 | 0.3816 | 0.2676 |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | expert | 602 | 0.0694 | 0.7516 | 0.4336 | 0.2508 |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | undergraduate | 602 | 0.0648 | 0.7869 | 0.2991 | 0.19 |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | layperson | 602 | 0.0656 | 0.9101 | 0.2953 | 0.1966 |

## Paired per-paper tests: expert vs layperson (Wilcoxon + Cohen's d)

| model | metric | n | wilcoxon p | cohens d |
|---|---|---|---|---|
| deepseek-v4-flash | NLI contradiction | 602 | 0.6603234669426257 | 0.0502 |
| deepseek-v4-flash | unsupported claims | 50 | 6.15385866495752e-07 | 0.9062 |
| deepseek-v4-flash | hallucination index | 50 | 3.645289294905194e-08 | 1.1907 |
| kimi-k3 | NLI contradiction | 602 | 0.004599338677098682 | 0.0933 |
| kimi-k3 | unsupported claims | 50 | 4.597325236447611e-07 | 0.9696 |
| kimi-k3 | hallucination index | 50 | 7.798730550234723e-08 | 0.9484 |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | NLI contradiction | 602 | 0.1064286445312959 | 0.0976 |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | unsupported claims | 50 | 0.06576782655637058 | 0.2879 |
| unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit | hallucination index | 50 | 0.22756046584312595 | 0.1714 |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | NLI contradiction | 602 | 0.4336316862862958 | 0.0376 |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | unsupported claims | 50 | 0.0024936700290530294 | 0.4882 |
| unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit | hallucination index | 50 | 0.010235000033251859 | 0.3694 |

## Correlations

- word_count vs unsupported_rate: r=0.1136, p=0.0053, n=600
- scibert_perplexity vs contradiction_rate: r=-0.0111, p=0.3458, n=7224
