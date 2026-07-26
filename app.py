import os
import re
import io
import base64
import json
import math
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import google.generativeai as genai
import googlemaps
from dotenv import load_dotenv
from gtts import gTTS

load_dotenv()

app = Flask(__name__)
CORS(app)

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

model = genai.GenerativeModel('gemini-flash-latest')

try:
    search_model = genai.GenerativeModel('gemini-flash-latest', tools="google_search")
except:
    search_model = model

gmaps = googlemaps.Client(key=os.getenv("GOOGLE_MAPS_API_KEY"))


def clean_text(text):
    """彻底过滤所有 Markdown 符号，防止语音乱读星号"""
    return re.sub(r'[*_#]', '', text)


def generate_audio_base64(text):
    try:
        tts = gTTS(text=text, lang='en', tld='co.uk', slow=False)
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        return base64.b64encode(fp.read()).decode('utf-8')
    except Exception as e:
        print(f"[WARN] TTS Failed: {e}")
        return None


def calc_distance(lat1, lon1, lat2, lon2):
    return math.hypot(lat1 - lat2, lon1 - lon2)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/api/navigate', methods=['POST'])
def navigate():
    data = request.json
    user_command = data.get('command')
    history = data.get('history', [])
    user_lat = data.get('lat', 55.8715)
    user_lng = data.get('lng', -4.2887)

    try:
        chat_context = ""
        for msg in history[-6:]:
            role = "User" if msg['role'] == 'user' else "AI"
            chat_context += f"{role}: {msg['text']}\n"

        print(f"\n[INFO] User says: {user_command}")

        # ==========================================
        # STEP 1: AI 智能体大脑
        # ==========================================
        agent_prompt = f"""
        You are the brain of an intelligent travel assistant for the elderly and disabled.
        CRITICAL CONTEXT: The user is currently at GPS ({user_lat}, {user_lng}) in Glasgow. NEVER ask the user where they are.
        Chat History: {chat_context}
        User's latest command: "{user_command}"

        Analyze the request and output ONLY a valid JSON object.
        {{
            "theme_change": "dark" or "light" or null,
            "speed_change": "slow" or "normal" or "fast" or null,
            "add_button": "Shortcut name to add" or null,
            "delete_button": "Shortcut name to remove" or null,
            "search_query": "The place or category the user is looking for (e.g., 'restaurant'). MUST provide if user wants to find ANY location.",
            "sort_by": "rating", "distance", or null,
            "travel_mode": "walking", "transit", "driving", or "bicycling",
            "action": "navigate", "list", or "search",
            "wheelchair_mentioned": true or false
        }}
        """
        raw_response = model.generate_content(agent_prompt).text.strip()

        match = re.search(r'\{.*\}', raw_response, re.DOTALL)
        if match:
            intent_data = json.loads(match.group(0))
        else:
            intent_data = {}

        print(f"[INFO] AI Brain Decision: {intent_data}")

        settings_to_apply = {}
        if intent_data.get("theme_change"): settings_to_apply["theme"] = intent_data["theme_change"]
        if intent_data.get("speed_change"): settings_to_apply["voice_speed"] = intent_data["speed_change"]

        add_button_name = intent_data.get("add_button")
        delete_button_name = intent_data.get("delete_button")
        search_query = intent_data.get("search_query")
        sort_by = intent_data.get("sort_by")
        action = intent_data.get("action", "navigate")
        travel_mode = intent_data.get("travel_mode", "walking")
        wheelchair_mentioned = intent_data.get("wheelchair_mentioned", False)

        if travel_mode not in ["walking", "transit", "driving", "bicycling"]:
            travel_mode = "walking"

        # ------------------------------------------
        # A: 快捷键操作
        # ------------------------------------------
        if add_button_name or delete_button_name:
            reply_text = ""
            if add_button_name: reply_text += f"I have added a quick button for {add_button_name}. "
            if delete_button_name: reply_text += f"I have removed the quick button for {delete_button_name}. "
            clean_reply = clean_text(reply_text.strip())
            return jsonify({
                "success": False, "settings": settings_to_apply, "add_button": add_button_name,
                "delete_button": delete_button_name, "reply": clean_reply, "audio": generate_audio_base64(clean_reply)
            })

        # ------------------------------------------
        # B: 纯聊天或常识联网检索
        # ------------------------------------------
        if not search_query and action == "search":
            search_prompt = f"CRITICAL CONTEXT: User is at GPS ({user_lat}, {user_lng}) in Glasgow. Do NOT ask where they are.\nUser asks: {user_command}\nHistory: {chat_context}\nAnswer friendly and concisely. DO NOT use markdown like asterisks (*)."
            try:
                chat_reply = search_model.generate_content(search_prompt).text.strip()
            except Exception:
                chat_reply = model.generate_content(search_prompt).text.strip()

            clean_reply = clean_text(chat_reply)
            return jsonify({"success": False, "settings": settings_to_apply, "reply": clean_reply,
                            "audio": generate_audio_base64(clean_reply)})

        # ------------------------------------------
        # C: 地点查询与排序
        # ------------------------------------------
        origin_coords = f"{user_lat},{user_lng}"
        places_result = gmaps.places(query=f"{search_query}, Glasgow", location=(user_lat, user_lng), radius=5000)

        results = places_result.get('results', [])
        if not results:
            err = clean_text(f"Sorry, I couldn't find any {search_query} nearby.")
            return jsonify(
                {"success": False, "settings": settings_to_apply, "reply": err, "audio": generate_audio_base64(err)})

        if sort_by == "rating":
            results = sorted(results, key=lambda x: x.get('rating', 0), reverse=True)
        else:
            results = sorted(results, key=lambda x: calc_distance(user_lat, user_lng, x['geometry']['location']['lat'],
                                                                  x['geometry']['location']['lng']))

        best_match = results[0]
        exact_dest_name = best_match['name']
        place_rating = best_match.get('rating', 'N/A')
        place_id = best_match.get('place_id')
        exact_coords = f"{best_match['geometry']['location']['lat']},{best_match['geometry']['location']['lng']}"

        top_3 = results[:3]
        places_info = "\n".join([f"- {p['name']} (Rating: {p.get('rating', 'N/A')})" for p in top_3])

        # ------------------------------------------
        # D: 无障碍轮椅检索
        # ------------------------------------------
        wheelchair_info = "Unknown"
        try:
            details = gmaps.place(place_id, fields=['wheelchair_accessible_entrance'])
            if 'wheelchair_accessible_entrance' in details.get('result', {}):
                is_accessible = details['result']['wheelchair_accessible_entrance']
                wheelchair_info = "Yes" if is_accessible else "No"
        except:
            pass

        # ------------------------------------------
        # E: 核心画线与台阶检索
        # ------------------------------------------
        directions_result = gmaps.directions(origin_coords, exact_coords, mode=travel_mode)

        if not directions_result:
            err = clean_text(f"Sorry, I couldn't find a {travel_mode} route to {exact_dest_name}.")
            return jsonify(
                {"success": False, "settings": settings_to_apply, "reply": err, "audio": generate_audio_base64(err)})

        leg = directions_result[0]['legs'][0]
        distance_text = leg['distance']['text']
        duration_text = leg['duration']['text']

        encoded_polyline = directions_result[0]['overview_polyline']['points']
        decoded_points = googlemaps.convert.decode_polyline(encoded_polyline)
        route_coords = [[p['lat'], p['lng']] for p in decoded_points]

        raw_instructions = []
        has_stairs = False
        for step in leg['steps']:
            clean_text_step = re.sub('<[^<]+>', '', step.get('html_instructions', ''))
            if 'transit_details' in step:
                line = step['transit_details'].get('line', {})
                vehicle = line.get('vehicle', {}).get('name', 'Transit')
                line_name = line.get('short_name', line.get('name', ''))
                clean_text_step += f" [Take {vehicle} {line_name}]"
            raw_instructions.append(clean_text_step)
            if "stairs" in clean_text_step.lower() or "steps" in clean_text_step.lower():
                has_stairs = True
        raw_route_string = " -> ".join(raw_instructions)

        # ==========================================
        # STEP 2: 终极分流：列表推荐 VS 明确导航
        # ==========================================
        if action == "list":
            answer_prompt = f"""
            User's command: "{user_command}"
            Nearby places found:
            {places_info}

            Best match chosen for navigation: {exact_dest_name}
            Data: Rating {place_rating}/5.0, Travel mode: {travel_mode}, Time: {duration_text}
            Wheelchair Accessible: {wheelchair_info}
            Route contains STAIRS: {has_stairs}. Wheelchair user: {wheelchair_mentioned}.

            Task: 
            1. DO NOT use any markdown formatting (like asterisks *, bold, or italics).
            2. FIRST, clearly and conversationally list the top alternative choices and their ratings to the user.
            3. SECOND, tell the user you have mapped the route to the top recommendation ({exact_dest_name}), and mention the travel time.
            4. CRITICAL: If 'Route contains STAIRS' is True or 'Wheelchair Accessible' is No, AND wheelchair is mentioned, warn them strongly.
            5. Keep the tone friendly, like a caring human concierge.
            """
        else:
            answer_prompt = f"""
            User's command: "{user_command}"
            Best match chosen for navigation: {exact_dest_name}
            Data: Rating {place_rating}/5.0, Travel mode: {travel_mode}, Time: {duration_text}
            Wheelchair Accessible: {wheelchair_info}
            Route contains STAIRS: {has_stairs}. Wheelchair user: {wheelchair_mentioned}.
            Route Steps: {raw_route_string}

            Task: 
            1. DO NOT use any markdown formatting (like asterisks *, bold, or italics).
            2. Tell the user you have mapped the route to {exact_dest_name}.
            3. Mention the travel time and summarize key directions concisely. 
            4. CRITICAL: If 'Route contains STAIRS' is True or 'Wheelchair Accessible' is No, AND wheelchair is mentioned, warn them strongly.
            5. Keep it conversational, encouraging, and under 4 sentences.
            """

        final_reply = model.generate_content(answer_prompt).text.strip()
        final_reply = clean_text(final_reply)

        return jsonify({
            "success": True,
            "settings": settings_to_apply,
            "reply": final_reply,
            "route_coords": route_coords,
            "audio": generate_audio_base64(final_reply)
        })

    except Exception as e:
        print(f"[ERROR] {str(e)}")
        err = "I encountered an error. Please try again."
        return jsonify({"success": False, "reply": err, "audio": generate_audio_base64(err)})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)