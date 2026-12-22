import torch
ck = torch.load("codebot/model_pretrain.pt", map_location="cpu", weights_only=False)
print(type(ck))
if isinstance(ck, dict):
    keys=[k for k in ck.keys()]
    print("keys", keys[:15])
    for k in ["vocab_size","max_context_len","embed_dim","n_head","n_layer","ff_dim","dropout_rate"]:
        if k in ck: print(k, ck[k])
    sd = ck.get("model_state_dict") or ck.get("state_dict") or ck
    if isinstance(sd, dict):
        try: print("params", sum(v.numel() for v in sd.values() if hasattr(v,"numel")))
        except Exception as e: print("params err", e)
