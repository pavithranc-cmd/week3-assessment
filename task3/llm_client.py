"""Small LLM client for Task 3.

Backend:
  * OPENAI_API_KEY set  -> any OpenAI-compatible chat API (trainer's endpoint, Groq, ...).
    Optional: OPENAI_BASE_URL, LLM_MODEL. Keys come from the environment / a .env file
    that is git-ignored - never hard-coded.
  * otherwise           -> local Qwen2.5-0.5B-Instruct on CPU via transformers (no key).
"""
import os

LOCAL_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
_local = None


def backend_name() -> str:
    if os.getenv("OPENAI_API_KEY"):
        return f"API model {os.getenv('LLM_MODEL', 'gpt-4o-mini')}"
    return f"local {LOCAL_MODEL} on CPU"


def _load():
    global _local
    if _local is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(LOCAL_MODEL)
        model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL, dtype=torch.bfloat16).eval()
        _local = (tok, model)
    return _local


def generate(prompt: str, temperature: float = 0.7, max_tokens: int = 120,
             system: str | None = None) -> str:
    messages = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
    if os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI
        client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL") or None)
        r = client.chat.completions.create(model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
                                           messages=messages, temperature=temperature,
                                           max_tokens=max_tokens)
        return r.choices[0].message.content.strip()

    import torch
    tok, model = _load()
    inputs = tok.apply_chat_template(messages, add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True)
    kw = dict(max_new_tokens=max_tokens, pad_token_id=tok.eos_token_id)
    if temperature == 0:
        kw.update(do_sample=False)                       # temperature 0 = greedy decoding
    else:
        # only temperature should change the output: switch off default top-k / top-p
        kw.update(do_sample=True, temperature=temperature, top_k=0, top_p=1.0)
    with torch.no_grad():
        out = model.generate(**inputs, **kw)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
