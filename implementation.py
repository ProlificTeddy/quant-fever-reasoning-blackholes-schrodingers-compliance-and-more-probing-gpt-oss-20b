import torch
import numpy as np
from torch.nn import functional as F

class GPTOSS20BMock:
    def __init__(self):
        self.vocab_size = 50257  # Example vocab size
        self.hidden_size = 1024  # Example hidden size
        self.num_layers = 24     # Example number of layers

    def forward(self, input_ids):
        """
        Mock forward function to simulate GPT-OSS-20B behavior.
        """
        batch_size, seq_len = input_ids.shape
        logits = torch.randn(batch_size, seq_len, self.vocab_size)
        return logits

    def chain_of_thought(self, input_ids):
        """
        Simulates explicit chain-of-thought reasoning.
        """
        logits = self.forward(input_ids)
        probabilities = F.softmax(logits, dim=-1)
        reasoning_steps = torch.argmax(probabilities, dim=-1)
        return reasoning_steps

    def probe_failure_modes(self, input_ids):
        """
        Simulates probing for failure modes.
        """
        reasoning_steps = self.chain_of_thought(input_ids)
        quant_fever = torch.sum(reasoning_steps % 2 == 0).item()  # Example failure mode
        reasoning_blackholes = torch.sum(reasoning_steps == 0).item()  # Example failure mode
        schrodingers_compliance = torch.sum(reasoning_steps == self.vocab_size - 1).item()  # Example failure mode

        return {
            "quant_fever": quant_fever,
            "reasoning_blackholes": reasoning_blackholes,
            "schrodingers_compliance": schrodingers_compliance
        }

def generate_dummy_data(batch_size, seq_len, vocab_size):
    """
    Generates dummy input data for testing.
    """
    return torch.randint(0, vocab_size, (batch_size, seq_len))

if __name__ == '__main__':
    # Initialize the mock GPT-OSS-20B model
    model = GPTOSS20BMock()

    # Generate dummy input data
    batch_size = 4
    seq_len = 10
    input_ids = generate_dummy_data(batch_size, seq_len, model.vocab_size)

    # Probe failure modes
    failure_modes = model.probe_failure_modes(input_ids)

    # Print results
    print("Failure Modes Detected:")
    for mode, count in failure_modes.items():
        print(f"{mode}: {count}")