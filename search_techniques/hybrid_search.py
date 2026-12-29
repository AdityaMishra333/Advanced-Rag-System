from search_techniques.vector_search import vector_search
from search_techniques.keyword_search import keyword_search

def hybrid_search(question):

    list1 = vector_search(question)
    list2 = keyword_search(question)

    points = {}
    for i in [list1, list2]:
        for rank, name in enumerate(i):
            points[name] = points.get(name, 0) + 1 / (60 + rank + 1)

    best = sorted(points, key=points.get, reverse=True)

    return best[:20]
