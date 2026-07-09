import json
import uuid

from django.shortcuts import render

from .services import (
    SUPPORTED_MODELS,
    default_state,
    extract_ingredients_from_image_bytes,
    generate_meals,
    normalize_state,
    parse_ingredients_csv,
    run_nutrition_agent,
)

SESSION_STATE_KEY = "chef_state"
SESSION_OPTIONS_KEY = "chef_options"
SESSION_FINAL_KEY = "chef_final"
SESSION_NUTRI_INPUT_KEY = "nutri_input"
SESSION_NUTRI_REPLY_KEY = "nutri_reply"
SESSION_NUTRI_THREAD_KEY = "nutri_thread"


def chef_home(request):
    state = normalize_state(request.session.get(SESSION_STATE_KEY))
    options = request.session.get(SESSION_OPTIONS_KEY)
    final_plan = request.session.get(SESSION_FINAL_KEY)
    nutri_input = request.session.get(SESSION_NUTRI_INPUT_KEY, "")
    nutri_reply = request.session.get(SESSION_NUTRI_REPLY_KEY, "")

    error_message = ""
    success_message = ""

    if request.method == "POST":
        action = (request.POST.get("action") or "").strip()

        try:
            if action == "reset":
                state = default_state()
                options = None
                final_plan = None
                success_message = "Workflow reset to step 1."

            elif action == "controls":
                raw_creativity = request.POST.get("creativity", state["creativity"])
                raw_detail = request.POST.get("detail", state["detail"])
                raw_model = request.POST.get("model", state["model"])

                state["creativity"] = max(0.0, min(2.0, float(raw_creativity)))
                state["detail"] = raw_detail if raw_detail in {"concise", "detailed"} else "detailed"
                state["model"] = raw_model or state["model"]
                success_message = "Controls updated."

            elif action == "step1":
                if state["current_step"] != 1:
                    raise ValueError("Step 1 is locked because workflow already moved forward.")

                raw = request.POST.get("ingredients", "")
                parsed = parse_ingredients_csv(raw)

                uploaded_image = request.FILES.get("ingredients_image")
                extracted = []
                if uploaded_image:
                    extracted = extract_ingredients_from_image_bytes(
                        uploaded_image.read(),
                        uploaded_image.content_type or "image/png",
                        state,
                    )

                combined = sorted(set(state["available_ingredients"]) | set(parsed) | set(extracted))
                if not combined:
                    raise ValueError("Provide ingredients text or upload an ingredient image.")

                state["available_ingredients"] = combined
                state["current_step"] = 2
                success_message = "Step 1 complete. Move to Step 2."

            elif action == "step2":
                if state["current_step"] != 2:
                    raise ValueError("Step 2 is locked. Complete steps in order.")

                preferences = (request.POST.get("preferences") or "").strip()
                if not preferences:
                    raise ValueError("Preferences cannot be empty.")

                state["preferences"] = preferences
                state["current_step"] = 3
                success_message = "Step 2 complete. Move to Step 3."

            elif action == "step3":
                if state["current_step"] != 3:
                    raise ValueError("Step 3 is locked. Complete steps in order.")

                options = generate_meals("Generate 3 meal options based on current context.", state)
                state["current_step"] = 4
                success_message = "Step 3 complete. Choose a meal in Step 4."

            elif action == "step4":
                if state["current_step"] != 4:
                    raise ValueError("Step 4 is locked. Complete steps in order.")

                meal_name = (request.POST.get("selected_meal") or "").strip()
                if not meal_name:
                    raise ValueError("Please provide selected meal name.")

                state["selected_meal"] = meal_name
                state["current_step"] = 5
                success_message = "Step 4 complete. Generate final plan in Step 5."

            elif action == "step5":
                if state["current_step"] != 5:
                    raise ValueError("Step 5 is locked. Complete steps in order.")

                task = (
                    "Provide final meal plan focusing on the selected meal. "
                    f"Selected meal by user: {state['selected_meal']}"
                )
                final_plan = generate_meals(task, state)
                success_message = "Final plan generated."

            elif action == "nutri_analyze":
                user_text = (request.POST.get("nutrition_text") or "").strip()
                if not user_text:
                    raise ValueError("Nutrition input cannot be empty.")

                thread_id = request.session.get(SESSION_NUTRI_THREAD_KEY)
                if not thread_id:
                    thread_id = uuid.uuid4().hex
                    request.session[SESSION_NUTRI_THREAD_KEY] = thread_id

                nutri_input = user_text
                nutri_reply = run_nutrition_agent(user_text, thread_id)
                success_message = "Nutrition analysis ready."

            elif action == "nutri_reset":
                request.session.pop(SESSION_NUTRI_THREAD_KEY, None)
                nutri_input = ""
                nutri_reply = ""
                success_message = "Nutrition session cleared."

            else:
                error_message = "Unknown action."

        except Exception as exc:
            error_message = str(exc)

        request.session[SESSION_STATE_KEY] = state
        request.session[SESSION_OPTIONS_KEY] = options
        request.session[SESSION_FINAL_KEY] = final_plan
        request.session[SESSION_NUTRI_INPUT_KEY] = nutri_input
        request.session[SESSION_NUTRI_REPLY_KEY] = nutri_reply

    options_json = json.dumps(options, indent=2, ensure_ascii=True) if options else ""
    final_plan_json = json.dumps(final_plan, indent=2, ensure_ascii=True) if final_plan else ""

    context = {
        "state": state,
        "options": options,
        "final_plan": final_plan,
        "options_json": options_json,
        "final_plan_json": final_plan_json,
        "supported_models": SUPPORTED_MODELS,
        "error_message": error_message,
        "success_message": success_message,
        "nutri_input": nutri_input,
        "nutri_reply": nutri_reply,
    }
    return render(request, "chef/index.html", context)
