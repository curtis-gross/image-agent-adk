# Import key ADK components
from google.adk.agents import Agent

# Import the new image editing tools
from .tools.image_editing_tools import (
    create_or_edit_or_update_image,
    generate_video_from_image,
    outpaint_image,
)
# Import the tool for handling file uploads


# --- Image Agent Definition ---
try:
    root_agent = Agent(
        name="image_agent",
        model="gemini-2.5-flash-lite", # A fast model for routing and understanding intent
        description=(
            "An agent that can edit images, create videos from images, or outpaint images."
        ),
        instruction=(
            "You are a specialized image processing agent. Your primary function is to help users create, edit, or modify an image. "
            "You can perform a chain of operations on an image, like creating, then outpainting, then editing again.\n\n"
            "**Workflow:**\n"
            "1.  **Check for Input:** First, check if the user has uploaded an image. If not, you can create one from a text prompt using `create_or_edit_or_update_image`.\n"
            "2.  **Understand Intent:** Determine what the user wants to do: 'create', 'edit', 'generate a video', or 'outpaint'.\n"
            "3.  **Call the Right Tool:**\n"
            "    - For creating new images or general edits, use `create_or_edit_or_update_image`.\n"
            "    - To expand an image's borders, use `outpaint_image`.\n"
            "    - To create an animation, use `generate_video_from_image`.\n"
            "    - When a tool runs successfully, it returns an `artifact_name` for the resulting image.\n"
            "    - To perform another operation on **that same image**, you MUST take the `artifact_name` from the previous tool's result and pass it as the `source_artifact_name` argument to the next tool.\n"
            "    - For example, to outpaint an image you just created, call `outpaint_image(prompt=..., source_artifact_name='created_image_....png')`.\n"
            "    - **User Uploads:** If the user uploads an image, **YOU DO NOT NEED TO PASS IT**. The tools will automatically find and use the uploaded image. Just call the tool with the prompt.\n\n"
            "After the tool runs, report the `message` from the tool's result back to the user."
        ),
        tools=[
            create_or_edit_or_update_image,
            generate_video_from_image,
            outpaint_image,

        ],
    )
    print("✅ Image agent initialized successfully.")
except Exception as e:
    print(f"⚠️ Could not create Image agent. Error: {e}")

if __name__ == "__main__":
    print("\nImage Agent defined. To run, use the ADK web runner (`adk web`).")