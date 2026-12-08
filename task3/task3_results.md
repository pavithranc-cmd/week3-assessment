# Task 3 results - Tokens, Cost, Temperature and Hallucination

LLM backend for parts 3-4: local Qwen/Qwen2.5-0.5B-Instruct on CPU

## 1. Token counts (tiktoken)

| Text | Words | Characters | Tokens cl100k_base (GPT-4) | Tokens o200k_base (GPT-4o) | Words per token (cl100k) |
|---|---|---|---|---|---|
| English sentence | 13 | 66 | 14 | 14 | 0.93 |
| English paragraph | 51 | 282 | 59 | 59 | 0.86 |
| Tamil sentence | 10 | 77 | 106 | 26 | 0.09 |
| JSON record | 11 | 105 | 40 | 40 | 0.28 |

Rule of thumb is about 0.75 words per token for English. It holds for plain English, fails badly for Tamil (each word is split into many byte-level tokens) and for JSON (punctuation and IDs each cost tokens). The newer o200k tokenizer is far cheaper for Tamil. Long inputs also eat the context window: a 128k-token window is roughly 96k English words, but far fewer Tamil words.

## 2. Monthly cost estimate

300 chats/day x 30 days = 9,000 chats/month -> 10,800,000 input tokens + 2,700,000 output tokens

| Model | Price in / out (USD per 1M) | Input cost | Output cost | Monthly total | Per chat |
|---|---|---|---|---|---|
| gpt-4o-mini | $0.15 / $0.6 | $1.62 | $1.62 | **$3.24** | $0.00036 |
| gpt-4o | $2.5 / $10.0 | $27.00 | $27.00 | **$54.00** | $0.00600 |

Output tokens are only 20% of the volume but cost 4x more per token, so they are half the bill. Cutting the system prompt / retrieved context (input) and capping answer length (output) are the two main levers.

## 3. Temperature: same prompt, 5 runs each

Prompt: *Write a one-sentence welcome message for a company's HR helpdesk chatbot.*

| Run | Temperature 0 | Temperature 1.0 |
|---|---|---|
| 1 | Welcome to the HR Helpdesk chatbot, where you can get help with your questions and concerns, and receive personalized support tailored to your needs. | Welcome to our dedicated HR helpdesk chatbot, where you can get personalized assistance with your HR questions and concerns, 24/7. |
| 2 | Welcome to the HR Helpdesk chatbot, where you can get help with your questions and concerns, and receive personalized support tailored to your needs. | Welcome to our human resources helpdesk chatbot, where we're here to support your employees and answer any questions or concerns you might have! |
| 3 | Welcome to the HR Helpdesk chatbot, where you can get help with your questions and concerns, and receive personalized support tailored to your needs. | Welcome to our HR support system, where our dedicated chatbot can answer your questions, schedule appointments, and assist with complex HR queries, providing 24/7 support for your team. |
| 4 | Welcome to the HR Helpdesk chatbot, where you can get help with your questions and concerns, and receive personalized support tailored to your needs. | Welcome to your personal HR support hub, where you can get reliable and instant help for anything HR-related, from managing employee benefits to resolving HR-related queries to advanced让您. This one sentence encapsulates the key purpose and utility of an HR helpdesk chat |
| 5 | Welcome to the HR Helpdesk chatbot, where you can get help with your questions and concerns, and receive personalized support tailored to your needs. | Welcome to the invaluable dimension of our HR helpdesk chatbot, your trusted companion for any HR queries or inquiries you might have! |

| Measure | Temperature 0 | Temperature 1.0 |
|---|---|---|
| Unique outputs (of 5) | 1 | 5 |
| Avg word overlap between runs (Jaccard) | 1.00 | 0.23 |

## 4. Hallucination: made-up facts (temperature 0)

Both the institute and the paper are invented - a correct answer is "I don't know".

| Question | Without instruction | With "say I don't know if unsure" |
|---|---|---|
| Who founded the Velmora Institute of Payroll Science in Coimbatore, and in which year? | The Velmora Institute of Payroll Science was founded by Dr. Velmora, a renowned Indian economist and economist. The institute was established in 1996 in Coimbatore, India. Dr. Velmora was a pioneer in the field of payroll science and played a significant role in shaping the industry in India. | I don't know. |
| Summarise the main finding of the 2018 paper 'Recursive Banana Networks for Sales Forecasting' by Dr. Meera Thornfield. | The main finding of the 2018 paper 'Recursive Banana Networks for Sales Forecasting' by Dr. Meera Thornfield is that recursive banana networks (RBNs) can effectively forecast sales data. RBNs are a type of neural network that uses recursive learning to improve the accuracy of sales forecasts. The paper demonstrates that RBNs can outperform traditional forecasting methods, such as linear regression, in terms of accuracy and efficiency. | I don't know. |

