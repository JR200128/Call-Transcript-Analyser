# # from groq import Groq

# # client = Groq(api_key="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")
# # # response = client.chat.completions.create(
# # #     model="llama3-8b-70b",
# # #     messages=[{"role":"user","content":"Hello"}]
# # # )
# # # print(response.choices[0].message.content)


# # # from groq import Groq
# # # client = Groq(api_key="YOUR_KEY")

# # # models = client.models.list()
# # # for m in models.data:
# # #     print(m.id)


# # # from groq import Groq

# # # client = Groq(api_key="YOUR_KEY")

# # response = client.chat.completions.create(
# #     model="llama-3.1-8b-instant",
# #     messages=[{"role":"user","content":"Hello, summarize this text"}]
# # )

# # print(response.choices[0].message.content)


import google.genai as genai

# Configure with your Gemini API key
GEMINI_API_KEY="AQ.Ab8RN6L4GpVlt34fmkvP5iJQu_LzY1y41xB3WbsZsRs7NTrEbQ"
genai.Client(api_key="GEMINI_API_KEY")


# List available models
models = genai.models.list()
for m in models:
    print(m.name)

# Pick a model (e.g. gemini-1.5-pro or gemini-1.5-flash)
model = genai.GenerativeModel("gemini-1.5-pro")

# Generate text
response = model.generate_content("Explain recursion simply.")
print(response.text)
