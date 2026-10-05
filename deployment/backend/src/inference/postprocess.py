import pandas as pd

def convertLabelToItemId(labels, itemIdMappings):
    """
        Convert retrieval labels into the corresponding catalogue item IDs.
    """
    return [itemIdMappings[key] for key in labels]


def formatScores(retivalScores, itemIds):
    """
        Remove scores for duplicate catalogue items while preserving retrieval order.
    """
    seen = set()
    updatedScores = []
    for item, score in zip(itemIds, retivalScores):
        if item in seen:
            continue

        seen.add(item)
        updatedScores.append(score)

    return updatedScores


def retriveItems(itemIds, dataset):
    """
        Retrieve the catalogue metadata for the selected item IDs.
    """
    fullItems = dataset[dataset['item_id'].isin(itemIds)]

    # Filter out repeats
    keepIDX = []
    seen = set()
    for i, itemID in enumerate(fullItems["item_id"]):
        if itemID in seen:
            continue

        seen.add(itemID)
        keepIDX.append(i)

    return fullItems.iloc[keepIDX]



# 'item_id', 'item_name', 'product_type', 'main_image_id', 'other_image_id'
def formatOutput(items, retivalScores):
    """
        Format the retrieved products and similarity scores into the response returned by the API.
    """
    numItems = len(items)

    names = items["item_name"]
    types = items["product_type"]

    output = (f"We think the item is a {types.iloc[0][0]['value']}\n"
              f"We found top {numItems} similar items:\n")

    for i in range(numItems):
        output += f"- {names.iloc[i][0]['value']} ({retivalScores[i]*100:.2f}% match)\n"

    return output