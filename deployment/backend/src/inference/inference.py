import torch

def genEmbedding(model, image, device):
    image = image.to(device)
    model.eval()
    with torch.inference_mode():
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            embedding = model(image)

    embedding = torch.nn.functional.normalize(embedding.float(), dim=-1)

    return embedding

def retriveTopK(embedding, embeddings, k):
    simMat = torch.matmul(embedding, embeddings.T)
    
    scores, labels = torch.topk(simMat, k)
    
    return scores.cpu().numpy()[0], labels.cpu().tolist()[0]