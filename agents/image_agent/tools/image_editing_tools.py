import asyncio
import os
import base64
import json
import uuid
from typing import Any, Dict, Union, Optional, Tuple

from google import genai
from google.genai import types as genai_types
from google.adk.tools import ToolContext
import io
from PIL import Image as PIL_Image
import copy

# For making async HTTP requests to the Veo REST API
import httpx
# For authenticating with Google Cloud
import google.auth
import google.auth.transport.requests

# --- Client Initialization using google-genai ---
# This pattern initializes a single client that will be reused by all tools in this file.
try:
    PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT")
    LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
    if not PROJECT_ID:
        raise ValueError("GOOGLE_CLOUD_PROJECT environment variable not set.")

    # Configure the genai Client to use Vertex AI endpoints
    client = genai.Client(vertexai=True, project=PROJECT_ID, location="global")
    print(f"Successfully configured genai.Client for project '{PROJECT_ID}' in '{LOCATION}'")
    try:
        print(f"DEBUG: client.models dir: {dir(client.models)}")
    except:
        pass
except (ValueError, FileNotFoundError) as e:
    print(f"CRITICAL ERROR: Could not configure genai.Client. Image tools will be disabled. Error: {e}")
    client = None

# --- Model Configuration ---
BEST_MODEL = "gemini-2.5-flash-image"
EDIT_MODEL_NAME = BEST_MODEL
VIDEO_MODEL_ID = "veo-3.1-fast-generate-001"
OUTPAINT_IMAGEN_MODEL_NAME = BEST_MODEL
OUTPAINT_MODEL_NAME = BEST_MODEL

# --- Common Generation Config ---
generation_config = genai_types.GenerateContentConfig(
    temperature=1.0,
    top_p=0.95,
    max_output_tokens=8192,
    response_modalities=["TEXT", "IMAGE"],
    safety_settings=[
        genai_types.SafetySetting(category=c, threshold="BLOCK_NONE")
        for c in genai_types.HarmCategory
    ],
)
async def _find_image_input(
    tool_context: ToolContext,
    source_artifact_name: Optional[str],
    kwargs: Dict
) -> Tuple[Optional[genai_types.Part], Optional[Dict]]:
    """
    Helper to find an input image from an artifact name or other sources.
    The ADK passes uploaded files via the 'source_artifact_name' parameter.
    """
    print("[TOOL_LOG] _find_image_input: Searching for input image...")
    print(f"[TOOL_LOG] tool_context type: {type(tool_context)}")
    print(f"[TOOL_LOG] tool_context dir: {dir(tool_context)}")
    try:
        print(f"[TOOL_LOG] tool_context dict: {tool_context.__dict__}")
    except:
        pass

    # Priority 0: Check tool_context.user_content for implicit image passing in the current turn
    # This happens when the user uploads an image with the prompt.
    if hasattr(tool_context, "user_content") and tool_context.user_content:
        print("[TOOL_LOG] _find_image_input: Checking tool_context.user_content for images...")
        # Check parts in the user content
        if hasattr(tool_context.user_content, "parts"):
            for part in tool_context.user_content.parts:
                if hasattr(part, "inline_data") and part.inline_data:
                    # It's an image part!
                    print(f"[TOOL_LOG] _find_image_input: SUCCESS - Found image in user_content_parts. Mime: {part.inline_data.mime_type}")
                    return part, None
    
    # Priority 0.5: Check session history for the most recent user image
    # This handles multi-turn checks where the image was uploaded in a previous turn
    print("[TOOL_LOG] _find_image_input: Checking session history for recent images...")
    try:
        if hasattr(tool_context, "session") and hasattr(tool_context.session, "events"):
            # Iterate in reverse to find the last image
            for event in reversed(tool_context.session.events):
                # We only want images from the user
                role = getattr(event, "role", None) or getattr(event.content, "role", None)
                if role == "user":
                    content = getattr(event, "content", None)
                    if content and hasattr(content, "parts"):
                         for part in content.parts:
                              if hasattr(part, "inline_data") and part.inline_data:
                                   print(f"[TOOL_LOG] _find_image_input: SUCCESS - Found image in session history. Mime: {part.inline_data.mime_type}")
                                   # We found a valid image in history.
                                   # If source_artifact_name was NOT provided, we return this immediately.
                                   # If it WAS provided, we might still want this if the artifact load fails (fallback).
                                   # For now, let's treat it as a strong candidate.
                                   # We will return it ONLY IF we haven't successfully loaded an artifact (handled below or logic tweak).
                                   
                                   # Actually, let's return it immediately if source_artifact_name is None.
                                   if not source_artifact_name:
                                       return part, None
                                   
                                   # If source_artifact_name IS provided, we'll cache this found part to use as fallback
                                   # effectively handling the "hallucinated filename" case.
                                   fallback_history_part = part
                                   break
                if 'fallback_history_part' in locals():
                    break
    except Exception as e:
        print(f"[TOOL_LOG] _find_image_input: Error searching session history: {e}")

    # Priority 1: Check source_artifact_name. This is where the ADK places uploaded files
    # and artifact references from previous tool calls.
    if source_artifact_name:
        print(f"[TOOL_LOG] _find_image_input: Found source_artifact_name '{source_artifact_name}'. Attempting to load.")
        try:
            loaded_artifact = await tool_context.load_artifact(source_artifact_name)
            if isinstance(loaded_artifact, genai_types.Part) and hasattr(loaded_artifact, 'inline_data'):
                print(f"[TOOL_LOG] _find_image_input: SUCCESS - Loaded artifact '{source_artifact_name}' is a valid image Part.")
                return loaded_artifact, None
            else:
                artifact_type = type(loaded_artifact).__name__
                error_msg = f"Artifact '{source_artifact_name}' loaded but is of invalid type '{artifact_type}'."
                print(f"[TOOL_LOG] _find_image_input: ERROR - {error_msg}")
                
                # FALLBACK: If we found an image in history, use it instead of failing hard on the hallucinated name
                if 'fallback_history_part' in locals() and fallback_history_part:
                    print(f"[TOOL_LOG] _find_image_input: Fallback - Ignoring invalid artifact and using valid image found in session history.")
                    return fallback_history_part, None

                return None, {"success": False, "error": error_msg}
        except Exception as e:
            error_msg = f"Failed to load artifact '{source_artifact_name}': {e}"
            print(f"[TOOL_LOG] _find_image_input: ERROR - {error_msg}")
            
            # FALLBACK: If we found an image in history, use it
            if 'fallback_history_part' in locals() and fallback_history_part:
                print(f"[TOOL_LOG] _find_image_input: Fallback - Ignoring failed artifact load and using valid image found in session history.")
                return fallback_history_part, None
            
            # Try to load as a direct file path if artifact load failed (Legacy/Debug logic)
            if os.path.exists(source_artifact_name):
                print(f"[TOOL_LOG] _find_image_input: Artifact not found in store, but found as local file: {source_artifact_name}")
                try:
                    with open(source_artifact_name, "rb") as f:
                        file_bytes = f.read()
                    import filetype
                    kind = filetype.guess(file_bytes)
                    mime_type = kind.mime if kind else "image/png"
                    print(f"[TOOL_LOG] _find_image_input: Loaded local file. Mime: {mime_type}")
                    loaded_part = genai_types.Part(inline_data=genai_types.Blob(mime_type=mime_type, data=file_bytes))
                    return loaded_part, None
                except Exception as read_err:
                    print(f"[TOOL_LOG] _find_image_input: Failed to read local file: {read_err}")

            return None, {"success": False, "error": error_msg}
        except Exception as e:
            error_msg = f"Failed to load artifact '{source_artifact_name}': {e}"
            print(f"[TOOL_LOG] _find_image_input: ERROR - {error_msg}")
            
            # Use os.walk only if direct check failed and it doesn't look like a path
            if not os.path.isabs(source_artifact_name):
                 print(f"[TOOL_LOG] DEBUG SHOT: Searching for '{source_artifact_name}' on disk...")
                 try:
                    found_path = None
                    cwd = os.getcwd()
                    print(f"[TOOL_LOG] CWD: {cwd}")
                    for root, dirs, files in os.walk(cwd):
                        if source_artifact_name in files:
                            found_path = os.path.join(root, source_artifact_name)
                            break
                    
                    if found_path:
                        print(f"[TOOL_LOG] FOUND FILE ON DISK AT: {found_path}")
                        # If found, try to load it!
                        try:
                            with open(found_path, "rb") as f:
                                file_bytes = f.read()
                            import filetype
                            kind = filetype.guess(file_bytes)
                            mime_type = kind.mime if kind else "image/png"
                            print(f"[TOOL_LOG] _find_image_input: Loaded found file. Mime: {mime_type}")
                            loaded_part = genai_types.Part(inline_data=genai_types.Blob(mime_type=mime_type, data=file_bytes))
                            return loaded_part, None
                        except Exception as load_err:
                            print(f"[TOOL_LOG] Failed to load found file: {load_err}")

                    else:
                        print(f"[TOOL_LOG] File NOT found in CWD tree.")
                 except Exception as search_err:
                    print(f"[TOOL_LOG] Search failed: {search_err}")

            return None, {"success": False, "error": error_msg}

    # Priority 2: Fallback for other potential (but less likely) ways an image could be passed.
    all_parts = kwargs.get("uploaded_files", []) + kwargs.get("prompt_parts", [])
    if all_parts:
        print("[TOOL_LOG] _find_image_input: No source artifact. Checking fallback 'uploaded_files' and 'prompt_parts'.")
        for part in all_parts:
            if hasattr(part, 'inline_data') and part.inline_data and 'image' in part.inline_data.mime_type:
                print("[TOOL_LOG] _find_image_input: SUCCESS - Found image in fallback parts.")
                return part, None
    
    # If we get here, no image was found in any source.
    print("[TOOL_LOG] _find_image_input: No image found in any source.")
    return None, None

async def create_or_edit_or_update_image(
    prompt: str, 
    tool_context: ToolContext, 
    source_artifact_name: Optional[str] = None, 
    aspect_ratio: str = "1:1",
    **kwargs
) -> Dict[str, Union[str, bool]]:
    """
    Creates a new image or edits an existing one based on a user's prompt.
    If an image is uploaded with the prompt, it will be edited.
    Otherwise, a new image will be created from the prompt.

    Args:
        prompt (str): The instruction for how to create or edit the image.
        tool_context (ToolContext): The context for saving artifacts.
        source_artifact_name (Optional[str]): The filename of a previously generated image artifact to use as input.
        aspect_ratio (str): The target aspect ratio. Supported ratios: "1:1", "3:2", "2:3", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9". Defaults to "1:1".
        **kwargs: Catches runner-injected arguments like 'prompt_parts' and 'uploaded_files'.

    Note:
        If a user uploads an image, it is automatically passed to this tool. You do not need to provide it via arguments.

    Returns:
        A dictionary with the result of the operation.
    """
    print(f"\n--- [TOOL CALL: create_or_edit_or_update_image] ---")
    print(f"[TOOL_LOG] Prompt: '{prompt}'")
    print(f"[TOOL_LOG] Source Artifact: {source_artifact_name}")
    print(f"[TOOL_LOG] Aspect Ratio: {aspect_ratio}")
    print(f"[TOOL_LOG] kwargs keys: {list(kwargs.keys())}")
    
    uploaded_files = kwargs.get("uploaded_files", [])
    if uploaded_files:
        print(f"[TOOL_LOG] create_or_edit_or_update_image: Found {len(uploaded_files)} uploaded files in kwargs.")
        for i, f in enumerate(uploaded_files):
            print(f"[TOOL_LOG]   File {i}: Type={type(f)}, Mime={getattr(f, 'mime_type', 'N/A')}")
    else:
        print("[TOOL_LOG] create_or_edit_or_update_image: No 'uploaded_files' in kwargs.")

    try:
        if not client:
            return {"success": False, "error": "Image editing tool is not configured."}

        # Call the updated helper with all possible sources
        image_part, error = await _find_image_input(
            tool_context=tool_context,
            source_artifact_name=source_artifact_name,
            kwargs=kwargs
        )
        if error:
            print(f"[TOOL_LOG] create_or_edit_or_update_image: _find_image_input returned error: {error}")
            return error
         
        request_contents = [genai_types.Part(text=prompt)]
        if image_part:
            print("[TOOL_LOG] create_or_edit_or_update_image: Image found. Performing EDIT operation.")
            request_contents.append(image_part)
        else:
            print("[TOOL_LOG] create_or_edit_or_update_image: No image found. Performing CREATE operation.")

        print(f"[TOOL_LOG] create_or_edit_or_update_image: Calling model '{EDIT_MODEL_NAME}'...")
        
        # Create a dynamic config with the requested aspect ratio
        current_config = genai_types.GenerateContentConfig(
            temperature=1.0,
            top_p=0.95,
            max_output_tokens=8192,
            response_modalities=["TEXT", "IMAGE"],
            safety_settings=[
                genai_types.SafetySetting(category=c, threshold="BLOCK_NONE")
                for c in genai_types.HarmCategory
            ],
            image_config=genai_types.ImageConfig(
                aspect_ratio=aspect_ratio,
                image_size="1K",
                output_mime_type="image/png",
            ),
        )

        response = await asyncio.to_thread(
            client.models.generate_content,
            model=EDIT_MODEL_NAME,
            contents=[genai_types.Content(role="user", parts=request_contents)],
            config=current_config,
        )

        print("[TOOL_LOG] create_or_edit_or_update_image: Model response received.")
        if not response.candidates:
            error_message = "Image generation failed. The model did not return any content."
            print(f"[TOOL_LOG] create_or_edit_or_update_image: ERROR - {error_message}")
            if hasattr(response, 'prompt_feedback') and response.prompt_feedback and response.prompt_feedback.block_reason:
                error_message += f" Reason: {response.prompt_feedback.block_reason.name}"
            return {"success": False, "error": error_message}

        generated_image_part = None
        for part in response.candidates[0].content.parts:
            if hasattr(part, 'inline_data') and part.inline_data and 'image' in part.inline_data.mime_type:
                print("[TOOL_LOG] create_or_edit_or_update_image: Found generated image in model response.")
                generated_image_part = part
                break

        if not generated_image_part:
            print("[TOOL_LOG] create_or_edit_or_update_image: ERROR - Model response did not contain a valid image part.")
            return {"success": False, "error": "Model did not return a valid image."}

        op_type = "edited" if image_part else "created"
        artifact_filename = f"{op_type}_image_{aspect_ratio.replace(':','x')}_{uuid.uuid4()}.png"
        
        print(f"[TOOL_LOG] create_or_edit_or_update_image: Saving artifact as '{artifact_filename}'...")
        await tool_context.save_artifact(filename=artifact_filename, artifact=generated_image_part)
        print(f"[TOOL_LOG] create_or_edit_or_update_image: SUCCESS - Artifact saved.")

        return {
            "success": True,
            "message": f"Image {op_type} successfully with aspect ratio {aspect_ratio} and saved as {artifact_filename}.",
            "artifact_name": artifact_filename,
        }
    except Exception as e:
        print(f"[TOOL_LOG] create_or_edit_or_update_image: CRITICAL ERROR - An exception occurred: {e}")
        return {"success": False, "error": f"Failed to create or edit image: {e}"}

async def generate_video_from_image(
    prompt: str, tool_context: ToolContext, source_artifact_name: Optional[str] = None, **kwargs
) -> Dict[str, Union[str, bool]]:
    """
    Generates a short video based on a starting image and a prompt using Veo.
    The input image MUST be either 16:9 or 9:16 aspect ratio.

    Args:
        prompt (str): The instruction for the video's content or animation.
        tool_context (ToolContext): The context for saving artifacts.
        source_artifact_name (Optional[str]): The filename of a previously generated image artifact to use as input.
        **kwargs: Catches runner-injected arguments like 'prompt_parts'.

    Note:
        If a user uploads an image, it is automatically passed to this tool. You do not need to provide it via arguments.

    Returns:
        A dictionary with the result of the operation.
    """
    try:
        if not client:
            return {"success": False, "error": "Video generation tool is not configured."}

        # introspection for debugging
        if hasattr(client, "models") and hasattr(client.models, "generate_videos"):
             print(f"INFO: client.models.generate_videos is available.")
        
        image_part, error = await _find_image_input(
            tool_context=tool_context,
            source_artifact_name=source_artifact_name,
            kwargs=kwargs
        )
        if error:
            return error

        if not image_part:
            return {"success": False, "error": "This tool requires an image. Upload an image or provide a 'source_artifact_name' from a previous step."}
        
        if not hasattr(image_part, 'inline_data') or not image_part.inline_data.mime_type:
             return {"success": False, "error": "The input image is not in the expected format (missing inline_data)."}

        # --- VALIDATE ASPECT RATIO ---
        try:
            from PIL import Image as PIL_Image
            import io
            pil_img = PIL_Image.open(io.BytesIO(image_part.inline_data.data))
            width, height = pil_img.size
            ratio = width / height
            
            # Allow some tolerance for "close enough" ratios
            is_16_9 = abs(ratio - (16/9)) < 0.1
            is_9_16 = abs(ratio - (9/16)) < 0.1
            
            if not (is_16_9 or is_9_16):
                return {
                    "success": False,
                    "error": f"Video generation requires a 16:9 or 9:16 aspect ratio. The current image seems to be {width}:{height} (~{ratio:.2f}). Please use `outpaint_image` first to adjust the aspect ratio to 16:9 or 9:16."
                }
            
            target_aspect_ratio_str = "16:9" if is_16_9 else "9:16"
            print(f"INFO: Aspects ratio check passed. Target: {target_aspect_ratio_str}")

        except Exception as e:
            print(f"WARN: Could not validate aspect ratio: {e}. Proceeding anyway.")
            target_aspect_ratio_str = "16:9" # Default fallback

        # --- GENERATION ---
        print(f"INFO: Starting Veo video generation for prompt: '{prompt}'")

        try:
            if hasattr(client.models, "generate_videos"):
                print("INFO: Using SDK method `client.models.generate_videos`")
                
                video_config = genai_types.GenerateVideosConfig(
                    number_of_videos=1,
                    aspect_ratio=target_aspect_ratio_str,
                    duration_seconds=6,
                    person_generation="allow_all",
                    # resolution="720p" # This might not be directly supported in the current genai_types.GenerateVideosConfig
                )
                
                # The SDK's generate_videos method expects specific arguments, NOT a list of contents.
                # Signature: (*, model, prompt, image, video, source, config)
                
                # We need to pass the image in a format the SDK accepts (Image or ImageDict).
                # Introspection showed types.Image accepts image_bytes and mime_type.
                
                # image_part.inline_data.data IS bytes.
                
                image_arg = genai_types.Image(
                    image_bytes=image_part.inline_data.data,
                    mime_type=image_part.inline_data.mime_type
                )
                
                # using asyncio.to_thread for the blocking SDK call
                operation = await asyncio.to_thread(
                    client.models.generate_videos,
                    model=VIDEO_MODEL_ID,
                    prompt=prompt,
                    image=image_arg,
                    config=video_config
                )
                
                print(f"INFO: Operation started: {operation.name}")
                
                # Manual Polling Loop matching the JS SDK pattern
                while True:
                    if operation.done:
                        break
                    
                    print(f"INFO: Waiting for video generation... ({operation.name})")
                    await asyncio.sleep(10)
                    
                    # Refresh operation status
                    # Using client.operations.get to get the latest status
                    # introspection showed 'operations' in client.
                    try:
                        # Assuming client.operations.get(name=...) or get(operation=...)
                        # JS uses: ai.operations.getVideosOperation({ operation: operation })
                        # Python SDK likely uses client.operations.get(name=operation.name)
                        # Introspection showed signature: (operation, *, config)
                        # Error 'str object has no attribute name' suggests it expects the object.
                        refreshed_op = await asyncio.to_thread(
                            client.operations.get,
                            operation=operation
                        )
                        operation = refreshed_op
                    except Exception as e:
                        print(f"WARN: Failed to refresh operation: {e}. Trying to proceed with existing object.")
                        # If refresh fails, we might be stuck, but let's loop hopefully.
                        pass
                
                print("INFO: Video generation job complete.")
                
                # In the Python SDK, the result might be in 'response' or 'result' property of the operation
                
                response = None
                if hasattr(operation, "result"):
                    # Check if result is a property with data
                     if operation.result:
                         response = operation.result
                
                if not response and hasattr(operation, "response"):
                    response = operation.response
                
                video_part = None
                if response and hasattr(response, "generated_videos") and response.generated_videos:
                    vid = response.generated_videos[0]
                    if hasattr(vid, "video"):
                        # Check for raw video_bytes first (as seen in debug logs)
                        if hasattr(vid.video, "video_bytes") and vid.video.video_bytes:
                            print("INFO: Found raw video_bytes in response.")
                            video_part = genai_types.Part(inline_data=genai_types.Blob(mime_type="video/mp4", data=vid.video.video_bytes))
                        # Then check for base64 encoded bytes
                        elif hasattr(vid.video, "bytes_base64_encoded") and vid.video.bytes_base64_encoded:
                            print("INFO: Found bytes_base64_encoded in response.")
                            video_bytes = base64.b64decode(vid.video.bytes_base64_encoded)
                            video_part = genai_types.Part(inline_data=genai_types.Blob(mime_type="video/mp4", data=video_bytes))
                        elif hasattr(vid.video, "uri") and vid.video.uri:
                            print(f"INFO: Video URI found: {vid.video.uri}. Attempting to download.")
                            # If URI is returned, we need to download it.
                            # This might require authentication for Vertex AI URIs.
                            async with httpx.AsyncClient(timeout=600.0) as http_client:
                                headers = {}
                                creds, _ = google.auth.default()
                                if creds:
                                    creds.refresh(google.auth.transport.requests.Request())
                                    headers["Authorization"] = f"Bearer {creds.token}"
                                
                                download_response = await http_client.get(vid.video.uri, headers=headers)
                                download_response.raise_for_status()
                                video_bytes = download_response.content
                                video_part = genai_types.Part(inline_data=genai_types.Blob(mime_type="video/mp4", data=video_bytes))
                
                if not video_part:
                     # One last check: maybe operation.result IS the response but it was None earlier?
                     # If response was None, we error out.
                     pass

                if not video_part:
                    return {"success": False, "error": "SDK operation completed but no video data found in response."}
                if not video_part:
                    return {"success": False, "error": "SDK operation completed but no video data found in response."}
            else:
                # Fallback to HTTPX if SDK method missing (though this block should ideally not be hit if client.models.generate_videos is available)
                print("INFO: SDK `generate_videos` not found. Falling back to HTTPX.")
                try:
                    print(f"DEBUG: Available methods in client.models: {dir(client.models)}")
                except:
                    pass
                
                creds, project_id_from_auth = google.auth.default()
                project_id = PROJECT_ID or project_id_from_auth
                if not project_id:
                    return {"success": False, "error": "Could not determine Google Cloud project ID."}

                auth_req = google.auth.transport.requests.Request()
                scoped_credentials = creds.with_scopes(['https://www.googleapis.com/auth/cloud-platform'])
                scoped_credentials.refresh(auth_req)
                auth_token = scoped_credentials.token

                api_endpoint = f"{LOCATION}-aiplatform.googleapis.com"
                predict_long_running_url = f"https://{api_endpoint}/v1/projects/{project_id}/locations/{LOCATION}/publishers/google/models/{VIDEO_MODEL_ID}:predictLongRunning"
                fetch_predict_operation_url = f"https://{api_endpoint}/v1/projects/{project_id}/locations/{LOCATION}/publishers/google/models/{VIDEO_MODEL_ID}:fetchPredictOperation"

                payload = {
                    "instances": [
                        {
                            "prompt": prompt,
                            "image": {
                                "bytesBase64Encoded": base64.b64encode(image_part.inline_data.data).decode("utf-8"),
                                "mimeType": image_part.inline_data.mime_type
                            }
                        }
                    ],
                    "parameters": {
                        "aspectRatio": target_aspect_ratio_str,
                        "durationSeconds": 6,
                        "personGeneration": "allow_all",
                        "includeRaiReason": True,
                        "resolution": "720p"
                    },
                }

                headers = {"Authorization": f"Bearer {auth_token}", "Content-Type": "application/json"}

                # Use http2=False to avoid ReadError issues often seen with long-running requests or specific Google servers
                async with httpx.AsyncClient(timeout=600.0, http2=False) as http_client:
                    print("INFO: Submitting video generation job to Veo via HTTPX (HTTP/1.1)...")
                    post_response = await http_client.post(predict_long_running_url, headers=headers, json=payload)
                    if post_response.status_code != 200:
                        print(f"ERROR: Video generation submission failed: {post_response.text}")
                        return {"success": False, "error": f"Failed to submit video job: {post_response.text}"}
                    
                    post_response.raise_for_status()
                    
                    full_operation_name = post_response.json()["name"]
                    print(f"✅ INFO: Job submitted. Full operation resource name from API: {full_operation_name}")
                    
                    video_part = None
                    while True:
                        await asyncio.sleep(10)
                        print(f"INFO: Polling operation status for {full_operation_name}...")
                        
                        polling_payload = {"operationName": full_operation_name}
                        get_response = await http_client.post(fetch_predict_operation_url, headers=headers, json=polling_payload)
                        
                        op_data = get_response.json()
                        if get_response.status_code != 200:
                            print(f"❌ ERROR: Polling request failed with status code {get_response.status_code}.")
                            get_response.raise_for_status()

                        if op_data.get("done"):
                            print("✅ INFO: Video generation job complete.")
                            if "error" in op_data:
                                return {"success": False, "error": f"Video generation failed: {op_data.get('error')}"}
                            
                            if videos := op_data.get("response", {}).get("videos", []):
                                if b64_data := videos[0].get("bytesBase64Encoded"):
                                    video_bytes = base64.b64decode(b64_data)
                                    video_part = genai_types.Part(inline_data=genai_types.Blob(mime_type="video/mp4", data=video_bytes))
                                else:
                                    return {"success": False, "error": "Operation completed but no base64 video data found."}
                            else:
                                return {"success": False, "error": "Operation completed but no video data found in response."}
                            break
        except Exception as e:
            error_type = type(e).__name__
            print(f"❌ ERROR during SDK video generation: {error_type}: {e}")
            return {"success": False, "error": f"Failed to generate video using SDK: {e}"}

        if not video_part:
            return {"success": False, "error": "An unexpected error occurred where the video processing finished without a result."}

        artifact_filename = f"generated_video_{uuid.uuid4()}.mp4"
        await tool_context.save_artifact(filename=artifact_filename, artifact=video_part)
        print(f"✅ SUCCESS: Artifact '{artifact_filename}' saved successfully.")

        return {
            "success": True,
            "message": f"Video generated successfully. Displaying it now.",
            "artifact_name": artifact_filename,
        }
    except Exception as e:
        error_type = type(e).__name__
        print(f"❌ CRITICAL ERROR in 'generate_video_from_image': {error_type}: {e}")
        if isinstance(e, httpx.HTTPStatusError):
            error_body = e.response.text
            print(f"DEBUG: HTTP Error Body: {error_body}")
            return {"success": False, "error": f"Failed to generate video. API Error: {e.response.status_code} - {error_body}."}
        return {"success": False, "error": f"Failed to generate video: An unexpected error occurred ({error_type})."}

async def outpaint_image(
    prompt: str, tool_context: ToolContext, source_artifact_name: Optional[str] = None, aspect_ratio: str = "16:9", **kwargs
) -> Dict[str, Union[str, bool]]:
    """
    Outpaints an image to a specified aspect ratio using Gemini 2.5 Flash.

    Args:
        prompt (str): A description of what to add to the extended areas or how to change the aspect ratio.
        tool_context (ToolContext): The context for saving artifacts.
        source_artifact_name (Optional[str]): The filename of a previously generated image artifact to use as input.
        aspect_ratio (str): The target aspect ratio. Supported ratios: "1:1", "3:2", "2:3", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9".
        **kwargs: Catches runner-injected arguments like 'prompt_parts'.

    Note:
        If a user uploads an image, it is automatically passed to this tool. You do not need to provide it via arguments.

    Returns:
        A dictionary with the result of the operation.
    """
    if not client:
        return {"success": False, "error": "Outpainting tool is not configured."}

    image_part, error = await _find_image_input(
        tool_context=tool_context,
        source_artifact_name=source_artifact_name,
        kwargs=kwargs
    )
    if error: return error
    if not image_part: return {"success": False, "error": "This tool requires an image. Upload an image or provide a 'source_artifact_name' from a previous step."}
    
    # 1. Prepare Config with Aspect Ratio
    print(f"[TOOL_LOG] outpaint_image: Configuring for aspect ratio {aspect_ratio}...")
    
    try:
        generate_content_config = genai_types.GenerateContentConfig(
            temperature=1.0,
            top_p=0.95,
            max_output_tokens=8192,
            response_modalities=["TEXT", "IMAGE"],
            safety_settings=[
                genai_types.SafetySetting(category=c, threshold="BLOCK_NONE")
                for c in genai_types.HarmCategory
            ],
            image_config=genai_types.ImageConfig(
                aspect_ratio=aspect_ratio,
                image_size="1K",
                output_mime_type="image/png",
            ),
        )
        
        # 2. Prepare Prompt
        # The user typically provides a simple prompt or just expects an extension.
        # We append a system-like instruction to guide the model if the user didn't be specific/
        full_prompt = f"{prompt}\nKeep the image the same except extend or change the aspect ratio to {aspect_ratio}."
        print(f"[TOOL_LOG] outpaint_image: Full prompt sent to model: '{full_prompt}'")

        contents = [
            genai_types.Content(
                role="user",
                parts=[image_part, genai_types.Part(text=full_prompt)]
            )
        ]

        # 3. Call Model
        print(f"[TOOL_LOG] outpaint_image: Calling model '{OUTPAINT_MODEL_NAME}'...")
        response = await asyncio.to_thread(
            client.models.generate_content,
            model=OUTPAINT_MODEL_NAME,
            contents=contents,
            config=generate_content_config,
        )

        print("[TOOL_LOG] outpaint_image: Model response received.")
        generated_image_part = None
        
        # Check for image in response
        if response.candidates:
            for part in response.candidates[0].content.parts:
                if hasattr(part, 'inline_data') and part.inline_data and 'image' in part.inline_data.mime_type:
                    generated_image_part = part
                    break
        
        if not generated_image_part:
            print("[TOOL_LOG] outpaint_image: ERROR - Model response did not contain a valid image part.")
            # Be helpful with error reporting
            err_details = response.text if hasattr(response, 'text') else "No text detail."
            return {"success": False, "error": f"Model did not return a valid image: {err_details}"}

        # 4. Save Artifact
        artifact_filename = f"outpainted_{aspect_ratio.replace(':','x')}_{uuid.uuid4()}.png"
        print(f"[TOOL_LOG] outpaint_image: Saving artifact as '{artifact_filename}'...")
        await tool_context.save_artifact(filename=artifact_filename, artifact=generated_image_part)
        
        return {
            "success": True, 
            "message": f"Image outpainted to {aspect_ratio} successfully and saved as {artifact_filename}.", 
            "artifact_name": artifact_filename
        }

    except Exception as e:
        print(f"[TOOL_LOG] outpaint_image: CRITICAL ERROR - {e}")
        return {"success": False, "error": f"Failed to outpaint image: {e}"}