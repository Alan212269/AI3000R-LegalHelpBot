import joblib
pipe = joblib.load("text_model_pipeline.joblib")

examples = [
    "My landlord increased the rent without any notice.",
    "I was denied my overtime payment after working extra hours.",
    "The online shop refuses to refund a broken phone under warranty."
]

for t, y in zip(examples, pipe.predict(examples)):
    print(f"{y} -> {t}")
