from .config import ALL_COURSES, COURSES, TOP_K, MIN_SCORE, UPLOAD_COURSE


def retrieve(store, question, course=ALL_COURSES):
    if course not in [ALL_COURSES, *COURSES.values(), UPLOAD_COURSE]:
        raise ValueError("Unknown course selection.")
    selected = None if course == ALL_COURSES else course
    return [(chunk, score) for chunk, score in store.search(question, selected, TOP_K)
            if score >= MIN_SCORE]
