import torch
from meshgpt_pytorch import MeshAutoencoder
from transformers import LlamaForCausalLM, LlamaConfig

class SmolLlamaMesh(torch.nn.Module):
    def __init__(self, autoencoder_path, llama_config):
        super().__init__()
        
        # 1. Load the autoencoder and freeze it
        self.autoencoder = MeshAutoencoder(...)
        self.autoencoder.load_state_dict(torch.load(autoencoder_path))
        self.autoencoder.eval()
        for param in self.autoencoder.parameters():
            param.requires_grad = False
            
        # 2. Initialize Smollama (Make sure that vocab_size == autoencoder codebook_size +
        # special tokens)
        self.llama = LlamaForCausalLM(llama_config)
        
        # 3. Initialize the speculator to assist LLAMA in generation

    def forward(self, vertices, faces, face_edges=None):
        # A. Transform geometry into tokens
        with torch.no_grad():
            codes = self.autoencoder.tokenize(
                vertices=vertices, 
                faces=faces, 
                face_edges=face_edges
            )
            
        # B. Flatten tokens if necessary and add BOS/EOS
        
        # C. Trains to predict the next token
        outputs = self.llama(input_ids=codes, labels=codes)
        
        return outputs.loss