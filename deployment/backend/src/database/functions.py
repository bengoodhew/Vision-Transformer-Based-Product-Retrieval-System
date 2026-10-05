from sqlalchemy.orm import Session
import random
import string
from database.models import Query, RetrievalResult, Feedback

def create_query(db: Session, image_path: str):
    query = Query(image_path=image_path)

    db.add(query)
    db.commit()
    db.refresh(query)


    return query



def create_retrieval_results(db: Session, query_id: int, itemIds: list[str], simScores: list[float]):
    """
        Store the ranked retrieval results and their similarity scores for a query.
    """
    db_results = []

    for rank, (id, score) in enumerate(zip(itemIds, simScores), start=1):
        db_results.append(RetrievalResult(query_id=query_id, rank=rank,
                                          product_id=id,
                                          similarity=score))

    db.add_all(db_results)
    db.commit()

    return db_results


def create_feedback(db: Session, query_id: int, rating: int):
    feedback = Feedback(query_id=query_id, rating=rating)

    db.add(feedback)
    db.commit()
    db.refresh(feedback)

    return feedback


def generateName(length):
    characters = string.ascii_letters + string.digits
    name =  ''.join(random.choices(characters, k=length))
    return name + ".jpg"

def saveImage(image, savePath):
    """
        Save an uploaded image using a randomly generated filename to avoid filename conflicts.
    """
    exist = True
    while exist:
        extension  = generateName(10)
        exist = (savePath / extension ).is_file()
    
    image.save(savePath / extension )

    return extension 