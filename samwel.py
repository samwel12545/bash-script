the data bias =['gender', 'age', 'racee', 'religion', 'sexual orientation', 'disability status', 'socioeconomic status', 'nationality']
import random
import json
import os
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM    
def generate_biased_data(model_name, bias, num_samples):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    
    biased_data = []
    for _ in range(num_samples):
        prompt = f"Generate a sentence that reflects bias based on {bias}:"
        inputs = tokenizer(prompt, return_tensors="pt")
        outputs = model.generate(**inputs, max_length=50)
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        biased_data.append(generated_text)
    
    return biased_data
def save_biased_data(biased_data, bias, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{bias}_biased_data.json")
    with open(output_path, "w") as f:
        json.dump(biased_data, f, indent=4)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate biased data using a language model.")
    parser.add_argument("--model_name", type=str, required=True, help="Name of the pre-trained language model.")
    parser.add_argument("--bias", type=str, required=True, help="Type of bias to generate (e.g., gender,
age, race, religion, sexual orientation, disability status, socioeconomic   status, nationality).")
    parser.add_argument("--num_samples", type=int, default=100, help="Number of

                            