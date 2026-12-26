from flask import Flask, render_template, request, jsonify
from openai import OpenAI

app = Flask(__name__)

# Connect to your local Ollama instance
# Use "http://host.docker.internal:11434/v1/" if running INSIDE a VS Code dev container
# Use "http://localhost:11434/v1/" if running directly on Windows
client = OpenAI(
    base_url="http://localhost:11434/v1/",
    api_key="ollama",
)
model_name = "phi4-mini"

SYSTEM_PROMPT = """You are an elite culinary chef and a registered dietitian.
Create recipes that are both deeply flavorful and nutritionally balanced.

Format every response cleanly using these exact Markdown sections:
### Dish Name
A short, appetizing one-sentence description.

### Prep & Nutrition Summary
- Prep / Cook Time
- Estimated Calories, Protein, Carbs, and Fats (per serving)

### Ingredients
Bullet list with exact measurements.

### Instructions
Clear, numbered cooking steps.

### Dietitian's Note
One concise sentence explaining why this meal is nutritious and one simple swap to make it lighter or higher-protein."""

def get_completion(
    prompt, client, model_name, temperature=0.7, max_completion_tokens=1000, top_p=1.0
):
    response = client.chat.completions.create(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        model=model_name,
        temperature=temperature,
        max_tokens=max_completion_tokens,
        top_p=top_p,
    )
    return response.choices[0].message.content


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/generate", methods=["POST"])
def generate_recipe():
    data = request.get_json() or {}
    ingredients = data.get("ingredients", "").strip()
    goal = data.get("goal", "Balanced Meal").strip()
    time_limit = data.get("time_limit", "30 min").strip()

    if not ingredients:
        return jsonify({"error": "Please enter at least one ingredient."}), 400

    prompt = f"""Create a delicious, balanced recipe using these available ingredients:
```{ingredients}```

Constraints:
- Nutrition goal: {goal}
- Max total time: {time_limit}
- You may assume basic pantry staples (salt, pepper, olive oil, garlic, water)."""

    try:
        recipe_text = get_completion(prompt, client, model_name)
        return jsonify({"recipe": recipe_text})
    except Exception as e:
        return jsonify({"error": f"Could not reach Ollama: {e}"}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)