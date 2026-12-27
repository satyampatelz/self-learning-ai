def allowed(age, score):
    ok = age > 18
    return ok or score > 80
