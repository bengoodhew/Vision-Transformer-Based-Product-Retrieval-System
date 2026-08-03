import pandas as pd

def convertLabelToItemId(labels, itemIdMappings):
    return [itemIdMappings[key] for key in labels]#


def formatScores(retivalScores, itemIds):
    seen = set()
    updatedScores = []
    for item, score in zip(itemIds, retivalScores):
        if item in seen:
            continue

        seen.add(item)
        updatedScores.append(score)

    return updatedScores


def retriveItems(itemIds, dataset):
    return dataset[dataset['item_id'].isin(itemIds)]



# 'item_id', 'item_name', 'product_type', 'main_image_id', 'other_image_id'
def formatOutput(items, retivalScores):
    numItems = len(items)
    numRetrival = len(retivalScores)

    names = items["item_name"]
    types = items["product_type"]

    output = (f"We think the item is a {types.iloc[0][0]['value']}\n"
              f"We found top {numItems} similar items:\n")
    
    for i in range(numItems):
        if i > numRetrival:
            break
        output += f"- {names.iloc[i][0]['value']} ({retivalScores[i]*100:.2f}% match)\n"

    return output