import pandas as pd

def convertLabelToItemId(labels, itemIdMappings):
    """
        Convert retrieval labels into the corresponding catalogue item IDs.
    """
    return [itemIdMappings[key] for key in labels]




def retriveItems(itemIds, scores, dataset):
    """
        Retrieve the catalogue metadata for the selected item IDs.
    """

    rankedItems = pd.DataFrame({
        "item_id": itemIds,
        "similarity": scores})

    # Keep the highest scoring image for each product
    rankedItems = rankedItems.drop_duplicates("item_id", keep="first")

    # Retrieve metadata while maintaining retrieval order
    items = rankedItems.merge(dataset.drop_duplicates("item_id"), on="item_id", how="inner", sort=False)

    retrievalScores = items.pop("similarity").tolist()

    return items, retrievalScores



# 'item_id', 'item_name', 'product_type', 'main_image_id', 'other_image_id'
def formatOutput(items, retrievalScores):
    """
        Format the retrieved products and similarity scores into the response returned by the API.
    """
    numItems = len(items)

    names = items["item_name"]
    types = items["product_type"].apply(lambda x: x[0]["value"])

    categoryScores = pd.DataFrame({"category": types.tolist(), "similarity": retrievalScores}).groupby("category")["similarity"].sum()
    categoryCounts = types.value_counts()
    categoryScores = categoryScores[categoryCounts >= 2]

    output = ""

    if retrievalScores[0] > 0.7:
        output = f"We think the item is a {types.iloc[0]}\n"
    elif not categoryScores.empty:
        output = f"We think the item is a {categoryScores.idxmax()}\n"

    output += f"We found top {numItems} similar items:\n"

    for i in range(numItems):
        output += f"- {names.iloc[i][0]['value']} ({retrievalScores[i]*100:.2f}% match)\n"

    return output