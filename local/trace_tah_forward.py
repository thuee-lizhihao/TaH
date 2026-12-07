"""Run the real TaH2 forward with a tiny, randomly initialized Qwen3."""

import argparse

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from tah2.model.tah_config import TaHConfig
from tah2.model.tah_model import TaHForCausalLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loops", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()

    torch.manual_seed(42)
    base_model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=16,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            attn_implementation="sdpa",
        )
    )
    model = TaHForCausalLM(
        base_model,
        TaHConfig(
            max_iter=args.loops,
            iter_decider="AlwaysIterDecider" if args.loops == 2 else "TrivialIterDecider",
            input_updater="Qwen3MLPUpdater",
            input_updater_kwargs={"hidden_size": 32, "intermediate_size": 32},
            weighted_hidden_method="even_mix" if args.loops == 2 else "stop_prob_mix",
            train_loss="NextTokenPredLoss",
            eval_loss="NextTokenPredLoss",
        ),
    ).train()

    input_ids = torch.tensor([[3, 5, 7]])
    labels = input_ids.clone()
    print(f"Input token IDs: {input_ids.tolist()}")
    backbone_pass = 0

    def show_backbone_pass(_module, _args, kwargs, output):
        nonlocal backbone_pass
        backbone_pass += 1
        embeddings = kwargs["inputs_embeds"]
        print(f"Qwen3 pass {backbone_pass}: {list(embeddings.shape)} -> {list(output.logits.shape)}")
        print(f"  First position, first four embedding values: {embeddings[0, 0, :4].tolist()}")

    with base_model.register_forward_hook(show_backbone_pass, with_kwargs=True):
        result = model(input_ids=input_ids, labels=labels)
    print(f"Passes per position: {result.iter_count.tolist()}")
    print(f"Next-token loss: {result.loss.item():.4f}")


if __name__ == "__main__":
    main()
