# AI Chef Django Frontend

This Django project provides a frontend for the AI Chef step-locked workflow.

## Workflow

1. Ingredients
2. Preferences
3. Meal Options
4. Selection
5. Final Plan

The flow is step-locked and uses structured JSON output from the model.

## Setup

1. Install dependencies from workspace root:

   pip install -r requirements.txt

2. Ensure .env exists in workspace root and contains:

   OPENAI_API_KEY=your_key
   TAVILY_API_KEY=your_tavily_key
   CHEF_PROVIDER=openai
   CHEF_MODEL=gpt-4o-mini
   NUTRI_MODEL=gpt-4o-mini
   DJANGO_SECRET_KEY=your_secret

3. Run migrations:

   cd django_ai_chef
   python manage.py migrate

4. Start server:

   python manage.py runserver

5. Open:

   http://127.0.0.1:8000/
