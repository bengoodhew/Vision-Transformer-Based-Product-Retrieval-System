from datasets import load_dataset


def loadData():
    """
        Load Product10k dataset from Hugging face and create mapping used by the PyTorch dataset and sampler.
    """
    data = load_dataset("nyris/products10k-traintest-v1")

    imageToItem = data.remove_columns(['img_file', 'sku'])
    
    itemToImage = genItemlabelToImageIdx(data)

    
    return imageToItem, itemToImage

def genItemlabelToImageIdx(imageToItem):
    """
        Reverse the image to item mapping into item to image index mapping.
    """
    itemIDToImIdx = {"train":{}, "test":{}}
    for option in ["train", "test"]:
        for idx, itemID in enumerate(imageToItem[option]["sku_label_id"]):
            if itemID in itemIDToImIdx[option]:
                itemIDToImIdx[option][itemID].append(idx)
                continue
            itemIDToImIdx[option][itemID] = [idx]

    return itemIDToImIdx






if __name__ == "__main__":
    loadData()