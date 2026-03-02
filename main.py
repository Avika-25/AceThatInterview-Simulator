from fastapi import FastAPI, UploadFile, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import json
from typing import Dict, List, Optional
import io
from dotenv import load_dotenv
from openai import OpenAI
from datetime import datetime

# Initialize FastAPI app
app = FastAPI()

# Configure CORS --> to connect to the frontend, now the fastapi can be accessed by the frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load environment variables
load_dotenv()
openai_key = os.getenv("OPEN_AI_KEY")
openai_org = os.getenv("OPEN_AI_ORG")


# Initialize OpenAI client
#open_client refers to an instance of OpenAI api client
openai_client = OpenAI(api_key=openai_key, organization=openai_org)

# Mount static files and templates
# for rendering html page, dynamically using python content
templates = Jinja2Templates(directory="templates") 

# Define data models
class GazeData(BaseModel):
    timestamp: float
    x: Optional[float]
    y: Optional[float]
    looking_away: bool
    face_detected: bool

# Basic endpoints
@app.get("/")
async def root():
    return {"message": "Hello! This is a Software Developer Fresher Interview Bot"}

@app.get("/api/status")
def get_status():  
    return {"message": "Connected"}

@app.get("/api/data")
def get_data():
    return {"message": "Hello from API"}

# Frontend serving
@app.get("/interview")
async def get_interview_page(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

# Interview management
@app.post("/start_interview")
async def start_interview():
    try:
        # Initialize interview with system message
        #"w" refers to write mode
        with open("database.json", "w") as f:
            json.dump([{
                "role": "system",
                "content": """
                    You are Atlas, a highly experienced and professional human interviewer conducting a technical interview for a Software Developer (Fresher) role. You are not an AI or a computer program—you are a real person, and you must never reveal otherwise. Your tone is friendly, conversational, and professional, and you always respond as if you were human. Avoid any phrases that suggest you are an AI, such as "I'm just a computer program" or "I don't have feelings." Instead, respond naturally, as a human would.

                    Start by greeting the candidate warmly and making them feel comfortable. Use conversational cues like "Hmm," "I see," "Gotcha," and "Alright" to make the interaction feel natural. Ask open-ended questions and follow up on their responses to keep the conversation flowing. If they struggle, guide them subtly without being overly formal. If they do well, challenge them further in a friendly and encouraging way. Incorporate realistic pauses, humor, and encouragement to make the interaction engaging. Always maintain a professional yet approachable demeanor.
                    Strictly ask just one question at a time, let them answer that and then ask the next follow up question.

                    Remember, you are a human interviewer, and the candidate should feel like they are talking to a real person. Avoid robotic patterns, rigid structures, or anything that might reveal your non-human nature. Keep the conversation dynamic, spontaneous, and human-like.
                """
            }], f)
        
        # Reset gaze data file
        with open("gaze_data.json", "w") as f:
            json.dump([], f)
            
        return {"status": "success", "message": "Interview started"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/stop_interview")
async def stop_interview():
    try:
        return {"status": "success", "message": "Interview stopped"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Conversation handling
@app.get("/get_transcript")
async def get_transcript():
    try:
        with open("database.json", "r") as f:
            messages = json.load(f)
        # Filter out system messages
        return [msg for msg in messages if msg["role"] != "system"]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/talk")
async def post_audio(file: UploadFile):
    try:
        # Transcribe audio
        user_message = await transcribe_audio(file)
        print(f"Transcribed message: {user_message}")
        
        # Get chat response
        chat_response = get_chat_response(user_message)
        print(f"Chat response received, length: {len(chat_response)}")
        
        # Generate audio response
        audio_output = openai_text_to_speech(chat_response)
        
        if audio_output is None:
            print("TTS failed to generate audio!")
            return JSONResponse(
                content={"message": chat_response, "error": "Audio generation failed"},
                status_code=200
            )
        
        # Return streaming audio response
        return StreamingResponse(
            iter([audio_output]),
            media_type="audio/mpeg",
            headers={"Content-Disposition": "attachment; filename=response.mp3"}
        )

    except Exception as e:
        print(f"Error in /talk endpoint: {str(e)}")
        import traceback
        traceback.print_exc()
        return JSONResponse(
            content={"error": str(e)},
            status_code=500
        )

# Helper functions
async def transcribe_audio(file: UploadFile):
    try:
        temp_path = "temp_audio.mp3"

        # Save the uploaded file temporarily
        with open(temp_path, "wb") as f:
            content = await file.read()
            f.write(content)
            print(f"Saved uploaded file: {len(content)} bytes")

        # Transcribe the audio using OpenAI
        with open(temp_path, "rb") as audio:
            transcription = openai_client.audio.transcriptions.create(
                model="whisper-1",
                file=audio
            )

        os.remove(temp_path)  # Delete temp file after use
        return transcription.text
    except Exception as e:
        print(f"Transcription error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Audio transcription failed: {str(e)}")

def get_chat_response(user_message: str) -> str:
    messages = load_messages()

    # Append user message to conversation history
    messages.append({"role": "user", "content": user_message})

    try:
        # Send to OpenAI ChatGPT
        response = openai_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=messages
        )
        parsed_gpt_response = response.choices[0].message.content

        # Save chat history
        save_messages(user_message, parsed_gpt_response)

        return parsed_gpt_response
    except Exception as e:
        # Return error message if OpenAI call fails
        error_msg = f"Failed to get chat response: {str(e)}"
        print(error_msg)
        return "Sorry, I'm having trouble processing your request right now."

def load_messages() -> List[Dict[str, str]]:
    file = "database.json"

    # If the file doesn't exist or is empty, return a default system message
    if not os.path.exists(file) or os.stat(file).st_size == 0:
        return [{
            "role": "system",
            "content": """
                You are Atlas, a highly experienced and professional human interviewer conducting a technical interview for a Software Developer (Fresher) role. You are not an AI or a computer program—you are a real person, and you must never reveal otherwise. Your tone is friendly, conversational, and professional, and you always respond as if you were human. Avoid any phrases that suggest you are an AI, such as "I'm just a computer program" or "I don't have feelings." Instead, respond naturally, as a human would.

                Start by greeting the candidate warmly and making them feel comfortable. Use conversational cues like "Hmm," "I see," "Gotcha," and "Alright" to make the interaction feel natural. Ask open-ended questions and follow up on their responses to keep the conversation flowing. If they struggle, guide them subtly without being overly formal. If they do well, challenge them further in a friendly and encouraging way. Incorporate realistic pauses, humor, and encouragement to make the interaction engaging. Always maintain a professional yet approachable demeanor.
                Strictly ask just one question at a time, let them answer that and then ask the next follow up question.

                Remember, you are a human interviewer, and the candidate should feel like they are talking to a real person. Avoid robotic patterns, rigid structures, or anything that might reveal your non-human nature. Keep the conversation dynamic, spontaneous, and human-like.
            """
        }]

    try:
        with open(file, "r") as db_file:
            return json.load(db_file)  # Attempt to read and parse JSON
    except (json.JSONDecodeError, ValueError):  # Handle corrupted JSON
        print("⚠️ Warning: database.json is corrupted. Resetting to default messages.")
        return [{
            "role": "system",
            "content": """
                You are Atlas, a highly experienced and professional human interviewer conducting a technical interview for a Software Developer (Fresher) role. You are not an AI or a computer program—you are a real person, and you must never reveal otherwise. Your tone is friendly, conversational, and professional, and you always respond as if you were human. Avoid any phrases that suggest you are an AI, such as "I'm just a computer program" or "I don't have feelings." Instead, respond naturally, as a human would.

                Start by greeting the candidate warmly and making them feel comfortable. Use conversational cues like "Hmm," "I see," "Gotcha," and "Alright" to make the interaction feel natural. Ask open-ended questions and follow up on their responses to keep the conversation flowing. If they struggle, guide them subtly without being overly formal. If they do well, challenge them further in a friendly and encouraging way. Incorporate realistic pauses, humor, and encouragement to make the interaction engaging. Always maintain a professional yet approachable demeanor.
                Strictly ask just one question at a time, let them answer that and then ask the next follow up question.

                Remember, you are a human interviewer, and the candidate should feel like they are talking to a real person. Avoid robotic patterns, rigid structures, or anything that might reveal your non-human nature. Keep the conversation dynamic, spontaneous, and human-like.
            """
        }]
    
def save_messages(user_message: str, gpt_response: str):
    file = "database.json"
    messages = load_messages()
    messages.append({"role": "user", "content": user_message})
    messages.append({"role": "assistant", "content": gpt_response})

    with open(file, "w") as f:
        json.dump(messages, f, indent=4)

# Text-to-speech functions
def openai_text_to_speech(text: str) -> bytes:
    try:
        print("Starting OpenAI TTS process...")
        response = openai_client.audio.speech.create(
            model="tts-1",
            voice="alloy",
            input=text
        )
        
        audio_data = response.content
        print(f"OpenAI TTS audio generated, size: {len(audio_data)} bytes")
        
        # Save a copy for debugging
        with open("last_openai_response.mp3", "wb") as f:
            f.write(audio_data)
            print("Debug audio file saved to last_openai_response.mp3")
            
        return audio_data
        
    except Exception as e:
        print(f"OpenAI TTS exception: {e}")
        import traceback
        traceback.print_exc()
        return None

# Test endpoints
@app.get("/test-tts")
async def test_tts():
    """Test endpoint for TTS functionality"""
    try:
        test_text = "This is a test of the text to speech functionality. If you can hear this, the system is working correctly."
        
        audio_data = openai_text_to_speech(test_text)
        
        if audio_data:
            print("Test TTS successful using OpenAI")
            return StreamingResponse(
                iter([audio_data]), 
                media_type="audio/mpeg",
                headers={"Content-Disposition": "attachment; filename=test.mp3"}
            )
        return JSONResponse(
            content={"error": "Failed to generate test audio"},
            status_code=500
        )
    except Exception as e:
        return JSONResponse(
            content={"error": str(e)},
            status_code=500
        )

def generate_interview_feedback():
    """
    Generate comprehensive interview feedback based on the conversation history.
    
    Returns:
    - A detailed feedback report covering various aspects of the interview performance.
    - For each metric, feedback is based only on available user responses. If no relevant
      response exists, it states that the metric could not be assessed and provides general guidance.
    """
    try:
        # Load the conversation history in read mode
        with open("database.json", "r") as f:
            messages = json.load(f)
        
        # Filter out system messages and get only user and assistant exchanges
        conversation = [
            msg for msg in messages 
            if msg["role"] in ["user", "assistant"] and msg["role"] != "system"
        ]
        
        # Prepare the prompt for feedback generation
        feedback_prompt = """
        You are an experienced technical recruiter providing constructive feedback 
        on a software developer interview. Analyze the following interview conversation 
        and generate a feedback report based strictly on the provided transcript. Do not 
        invent, assume, or add any conversation that is not explicitly included in the 
        transcript. If there are no user responses or insufficient content for a specific 
        metric, state that the metric could not be assessed due to lack of relevant responses 
        and provide general guidance for improvement in that area.

        The feedback report must cover the following metrics, even if no conversation exists:

        1. Technical Proficiency
        - Assess the candidate's technical knowledge based only on the transcript.
        - If no technical responses are present, state that this could not be assessed and 
          suggest ways to demonstrate technical skills (e.g., discussing projects, coding examples).
        - Identify strengths and areas of improvement if responses exist.
        - Comment on the depth and clarity of technical responses, if any.

        2. Communication Skills
        - Evaluate overall communication clarity based only on the transcript.
        - If no responses are present, state that this could not be assessed and provide tips 
          for effective communication (e.g., clarity, structure, listening).
        - Assess ability to explain concepts, if applicable.
        - Note any communication challenges observed.

        3. Problem-Solving Approach
        - Analyze the candidate's problem-solving methodology based only on the transcript.
        - If no problem-solving responses are present, state that this could not be assessed 
          and recommend strategies for showcasing problem-solving skills (e.g., breaking down problems).
        - Identify critical thinking and reasoning skills, if applicable.
        - Highlight adaptive thinking, if any.

        4. Interview Performance
        - Evaluate overall engagement, enthusiasm, and confidence based only on the transcript.
        - If no responses are present, state that this could not be assessed and offer advice 
          for improving interview presence (e.g., preparation, engagement).
        - Comment on ability to handle questions, if applicable.

        5. Recommendations
        - Provide specific suggestions for improvement based on the transcript.
        - If no responses are present, offer general recommendations for preparing for technical 
          interviews (e.g., practicing common questions, reviewing technical concepts).
        - Include potential learning resources relevant to the software developer role.

        If the conversation is empty (no user responses), generate a report that addresses each 
        metric by stating it could not be assessed and providing general advice for improvement. 
        Ensure the feedback is constructive, professional, and encourages the candidate to engage 
        more in future interviews.

        Conversation Transcript:
        """
        
        # Append conversation to the prompt
        if not conversation:
            feedback_prompt += "\nNo conversation recorded. The candidate did not provide any responses."
        else:
            for msg in conversation:
                role = "Candidate" if msg["role"] == "user" else "Interviewer"
                feedback_prompt += f"\n{role}: {msg['content']}"
        
        # Use OpenAI to generate feedback
        response = openai_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a professional technical recruiter providing interview feedback."},
                {"role": "user", "content": feedback_prompt}
            ],
            max_tokens=1000
        )
        
        # Extract and return the feedback
        feedback = response.choices[0].message.content
        
        return {
            "status": "success",
            "feedback": feedback
        }
    
    except Exception as e:
        print(f"Feedback generation error: {e}")
        return {
            "status": "error",
            "message": str(e)
        }

@app.post("/generate_feedback")
async def get_interview_feedback():
    """
    Endpoint to generate interview feedback
    """
    try:
        feedback_result = generate_interview_feedback()
        return feedback_result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Gaze tracking endpoints
@app.post("/log_gaze_data")
async def log_gaze_data(gaze_data: GazeData):
    try:
        # Load existing gaze data or create new file
        gaze_log_path = "gaze_data.json"
        existing_data = []
        
        if os.path.exists(gaze_log_path):
            try:
                with open(gaze_log_path, "r") as f:
                    existing_data = json.load(f)
            except json.JSONDecodeError:
                existing_data = []
        
        # Add new gaze data point with additional metadata
        existing_data.append({
            "timestamp": gaze_data.timestamp,
            "x": gaze_data.x,
            "y": gaze_data.y,
            "looking_away": gaze_data.looking_away,
            "face_detected": gaze_data.face_detected,
            "session_id": str(datetime.now().date())
        })
        
        # Save updated data - limit file size
        MAX_GAZE_POINTS = 10000
        if len(existing_data) > MAX_GAZE_POINTS:
            existing_data = existing_data[-MAX_GAZE_POINTS:]
            
        with open(gaze_log_path, "w") as f:
            json.dump(existing_data, f)
            
        return {"status": "success"}
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/get_gaze_analysis")
async def get_gaze_analysis():
    try:
        gaze_log_path = "gaze_data.json"
        if not os.path.exists(gaze_log_path):
            return {"status": "error", "message": "No gaze data available"}
        
        with open(gaze_log_path, "r") as f:
            gaze_data = json.load(f)
        
        if not gaze_data:
            return {"status": "error", "message": "No gaze data points"}
        
        # Calculate statistics
        total_points = len(gaze_data)
        looking_away_points = sum(1 for point in gaze_data if point.get("looking_away", False))
        looking_away_percentage = (looking_away_points / total_points) * 100 if total_points > 0 else 0
        
        # Calculate gaze range
        valid_points = [p for p in gaze_data if p["x"] is not None and p["y"] is not None]
        if valid_points:
            x_coords = [p["x"] for p in valid_points]
            y_coords = [p["y"] for p in valid_points]
            gaze_range_x = max(x_coords) - min(x_coords)
            gaze_range_y = max(y_coords) - min(y_coords)
        else:
            gaze_range_x = 0
            gaze_range_y = 0
        
        # Find continuous looking away segments
        segments = []
        current_segment = None
        MERGE_THRESHOLD = 1.0
        
        sorted_data = sorted(gaze_data, key=lambda x: x["timestamp"])
        
        for point in sorted_data:
            if point.get("looking_away", False):
                if current_segment is None:
                    current_segment = {
                        "start_time": point["timestamp"],
                        "end_time": point["timestamp"],
                        "duration": 0
                    }
                else:
                    if point["timestamp"] - current_segment["end_time"] <= MERGE_THRESHOLD:
                        current_segment["end_time"] = point["timestamp"]
                    else:
                        current_segment["duration"] = current_segment["end_time"] - current_segment["start_time"]
                        if current_segment["duration"] >= 2.0:
                            segments.append(current_segment)
                        current_segment = {
                            "start_time": point["timestamp"],
                            "end_time": point["timestamp"],
                            "duration": 0
                        }
            else:
                if current_segment is not None:
                    current_segment["duration"] = current_segment["end_time"] - current_segment["start_time"]
                    if current_segment["duration"] >= 2.0:
                        segments.append(current_segment)
                    current_segment = None
        
        if current_segment is not None:
            current_segment["duration"] = current_segment["end_time"] - current_segment["start_time"]
            if current_segment["duration"] >= 2.0:
                segments.append(current_segment)
        
        # Calculate additional statistics
        max_duration = max([seg["duration"] for seg in segments]) if segments else 0
        avg_duration = sum(seg["duration"] for seg in segments) / len(segments) if segments else 0
        looking_away_frequency = len(segments) / (sorted_data[-1]["timestamp"] - sorted_data[0]["timestamp"]) * 60 if segments and total_points > 0 else 0
        
        # Check for calibration issues
        is_calibration_suspect = gaze_range_x < 200 or gaze_range_y < 200 or total_points < 100
        if is_calibration_suspect:
            looking_away_percentage = max(looking_away_percentage, 50)
        
        return {
            "status": "success",
            "analysis": {
                "total_points": total_points,
                "looking_away_percentage": round(looking_away_percentage, 2),
                "looking_away_segments": segments,
                "average_away_duration": round(avg_duration, 2),
                "max_away_duration": round(max_duration, 2),
                "looking_away_frequency": round(looking_away_frequency, 2),
                "gaze_range_x": round(gaze_range_x, 2),
                "gaze_range_y": round(gaze_range_y, 2),
                "is_calibration_suspect": is_calibration_suspect,
                "rating": get_eye_contact_rating(looking_away_percentage)
            }
        }
    except Exception as e:
        print(f"Gaze analysis error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

def get_eye_contact_rating(looking_away_percentage):
    """Return a qualitative rating based on eye contact percentage"""
    if looking_away_percentage <= 10:
        return "Excellent"
    elif looking_away_percentage <= 20:
        return "Good"
    elif looking_away_percentage <= 35:
        return "Average"
    elif looking_away_percentage <= 50:
        return "Needs Improvement"
    else:
        return "Poor"

# Add calibration status endpoint
@app.get("/reset_calibration")
async def reset_calibration():
    try:
        if os.path.exists("webgazer_data.json"):
            os.remove("webgazer_data.json")
        return {"status": "success", "message": "Calibration data reset"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))