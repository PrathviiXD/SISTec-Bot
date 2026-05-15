from google import genai

client = genai.Client(api_key="AIzaSyA5fcsNTG3luUsKg_1XMVkxijglRPC-fu8")

for model_name in ["gemini-2.5-flash", "gemini-2.0-flash-lite", "gemini-flash-latest"]:
    try:
        response = client.models.generate_content(
            model=model_name,
            contents="test"
        )
        print(f"{model_name}: Success! {response.text}")
    except Exception as e:
        print(f"{model_name}: {e}")
