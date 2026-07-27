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

gmaps = googlemaps.Client(key=os.getenv("GOOGLE_MAPS_API_KEY"))


# ==========================================
# 🚀 工业级瀑布流降级调用 (Fallback Logic)
# ==========================================
def safe_gemini_call(prompt_data, use_search_tool=False):
    """
    自动尝试多个版本的 Gemini 模型。
    如果遇到 429 额度耗尽错误，自动无缝降级到更便宜/额度更大的模型。
    """
    models_to_try = [
        'gemini-flash-latest',  # 默认分配最新 3.6 版本
        'gemini-3.5-flash',  # 你的截图中支持的 3.5 版本
        'gemini-3.1-flash-lite',  # 最轻量级，免费额度巨大
        'gemini-3-flash-preview',
        'gemini-2.5-flash'
    ]

    for model_name in models_to_try:
        try:
            print(f"[INFO] Routing request to: {model_name} (Search: {use_search_tool})")

            # 动态实例化模型
            if use_search_tool:
                try:
                    temp_model = genai.GenerativeModel(model_name, tools="google_search")
                except Exception:
                    # 如果某些老模型不支持搜索工具，退回到普通模式
                    temp_model = genai.GenerativeModel(model_name)
            else:
                temp_model = genai.GenerativeModel(model_name)

            # 生成内容
            response = temp_model.generate_content(prompt_data)
            return response

        except Exception as e:
            print(f"[WARN] Model {model_name} failed with error: {e}")
            continue  # 报错后继续循环，尝试下一个模型

    # 如果列表里所有模型都报错了
    raise Exception("All Gemini fallback models exhausted due to rate limits or errors.")


def clean_text(text):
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
    audio_base64 = data.get('audio_base64')
    mime_type = data.get('mime_type')

    history = data.get('history', [])
    user_lat = data.get('lat', 55.8715)
    user_lng = data.get('lng', -4.2887)

    try:
        # ==========================================
        # 原生音频流解析 (STT)
        # ==========================================
        if audio_base64:
            print("[INFO] Processing raw audio via Gemini...")
            audio_bytes = base64.b64decode(audio_base64)
            audio_blob = {
                "mime_type": mime_type,
                "data": audio_bytes
            }

            # 调用封装好的 fallback 函数
            stt_response = safe_gemini_call([
                "Transcribe this audio exactly as spoken. Output ONLY the text. If there is no human speech, output EXACTLY 'NO_SPEECH'.",
                audio_blob
            ])
            user_command = stt_response.text.strip()
            print(f"[INFO] Gemini natively heard: {user_command}")

            if user_command == 'NO_SPEECH' or not user_command:
                err_text = "I couldn't hear you clearly. Please try again."
                return jsonify({"success": False, "reply": err_text, "audio": generate_audio_base64(err_text)})

        # ==========================================
        # 意图识别与历史分析
        # ==========================================
        chat_context = ""
        for msg in history[-6:]:
            role = "User" if msg['role'] == 'user' else "AI"
            chat_context += f"{role}: {msg['text']}\n"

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
            "search_query": "The place or category. MUST provide if user wants to find ANY location.",
            "sort_by": "rating", "distance", or null,
            "travel_mode": "walking", "transit", "driving", or "bicycling",
            "wheelchair_mentioned": true or false
        }}
        """

        # 调用封装好的 fallback 函数
        raw_response = safe_gemini_call(agent_prompt).text.strip()

        match = re.search(r'\{.*\}', raw_response, re.DOTALL)
        if match:
            intent_data = json.loads(match.group(0))
        else:
            intent_data = {}

        settings_to_apply = {}
        if intent_data.get("theme_change"): settings_to_apply["theme"] = intent_data["theme_change"]
        if intent_data.get("speed_change"): settings_to_apply["voice_speed"] = intent_data["speed_change"]

        add_button_name = intent_data.get("add_button")
        delete_button_name = intent_data.get("delete_button")
        search_query = intent_data.get("search_query")
        sort_by = intent_data.get("sort_by")
        travel_mode = intent_data.get("travel_mode", "walking")
        wheelchair_mentioned = intent_data.get("wheelchair_mentioned", False)

        if travel_mode not in ["walking", "transit", "driving", "bicycling"]:
            travel_mode = "walking"

        # A: 修改按钮
        if add_button_name or delete_button_name:
            reply_text = ""
            if add_button_name: reply_text += f"I have added a quick button for {add_button_name}. "
            if delete_button_name: reply_text += f"I have removed the quick button for {delete_button_name}. "
            clean_reply = clean_text(reply_text.strip())
            return jsonify({
                "success": False, "settings": settings_to_apply, "add_button": add_button_name,
                "delete_button": delete_button_name, "reply": clean_reply, "transcribed_text": user_command,
                "audio": generate_audio_base64(clean_reply)
            })

        # B: 纯聊天或联网搜索
        if not search_query:
            search_prompt = f"CRITICAL CONTEXT: User is at GPS ({user_lat}, {user_lng}) in Glasgow. Do NOT ask where they are.\nUser asks: {user_command}\nHistory: {chat_context}\nAnswer friendly and concisely. DO NOT use markdown like asterisks (*)."
            try:
                # 开启联网工具调用
                chat_reply = safe_gemini_call(search_prompt, use_search_tool=True).text.strip()
            except Exception:
                err_reply = "I'm having a little trouble thinking right now. Could you ask again?"
                return jsonify({"success": False, "settings": settings_to_apply, "reply": err_reply,
                                "transcribed_text": user_command, "audio": generate_audio_base64(err_reply)})

            clean_reply = clean_text(chat_reply)
            return jsonify({"success": False, "settings": settings_to_apply, "reply": clean_reply,
                            "transcribed_text": user_command, "audio": generate_audio_base64(clean_reply)})

        # C: 查地图
        origin_coords = f"{user_lat},{user_lng}"
        places_result = gmaps.places(query=f"{search_query}, Glasgow", location=(user_lat, user_lng), radius=5000)

        results = places_result.get('results', [])
        if not results:
            err = clean_text(f"Sorry, I couldn't find any {search_query} nearby.")
            return jsonify(
                {"success": False, "settings": settings_to_apply, "reply": err, "transcribed_text": user_command,
                 "audio": generate_audio_base64(err)})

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

        wheelchair_info = "Unknown"
        try:
            details = gmaps.place(place_id, fields=['wheelchair_accessible_entrance'])
            if 'wheelchair_accessible_entrance' in details.get('result', {}):
                wheelchair_info = "Yes" if details['result']['wheelchair_accessible_entrance'] else "No"
        except:
            pass

        directions_result = gmaps.directions(origin_coords, exact_coords, mode=travel_mode)

        if not directions_result:
            err = clean_text(f"Sorry, I couldn't find a {travel_mode} route to {exact_dest_name}.")
            return jsonify(
                {"success": False, "settings": settings_to_apply, "reply": err, "transcribed_text": user_command,
                 "audio": generate_audio_base64(err)})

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

        answer_prompt = f"""
        User's command: "{user_command}"
        Nearby places found:
        {places_info}

        Best match chosen for navigation: {exact_dest_name}
        Data: Rating {place_rating}/5.0, Travel mode: {travel_mode}, Time: {duration_text}
        Wheelchair Accessible: {wheelchair_info}
        Route contains STAIRS: {has_stairs}. Wheelchair user: {wheelchair_mentioned}.
        Route Steps: {raw_route_string}

        Task: 
        1. DO NOT use any markdown formatting.
        2. Tell the user you have mapped the route to the best option ({exact_dest_name}).
        3. Mention the travel time and summarize key directions concisely. 
        4. CRITICAL: If 'Route contains STAIRS' is True or 'Wheelchair Accessible' is No, AND wheelchair is mentioned, warn them strongly.
        5. Keep it conversational, encouraging, and under 4 sentences.
        """

        # 调用封装好的 fallback 函数
        final_reply = safe_gemini_call(answer_prompt).text.strip()
        final_reply = clean_text(final_reply)

        return jsonify({
            "success": True,
            "settings": settings_to_apply,
            "reply": final_reply,
            "transcribed_text": user_command,
            "route_coords": route_coords,
            "audio": generate_audio_base64(final_reply)
        })

    except Exception as e:
        print(f"[ERROR] Fatal API exhaustion or other error: {str(e)}")
        err = "I am currently overloaded with requests. Please try again in a few moments."
        return jsonify({"success": False, "reply": err, "audio": generate_audio_base64(err)})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)