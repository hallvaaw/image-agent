from ollama import chat
import cv2
import os
import json


class VisionTools:
    @staticmethod
    def analyze_image(path):
        if not os.path.exists(path):
            return {"error": f"File not found: {path}"}

        image = cv2.imread(path)

        if image is None:
            return {"error": f"Could not read image: {path}"}

        height, width, channels = image.shape

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)

        contours, _ = cv2.findContours(
            edges,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        return {
            "tool": "analyze_image",
            "path": path,
            "width": width,
            "height": height,
            "channels": channels,
            "brightness": float(gray.mean()),
            "edge_pixels": int(cv2.countNonZero(edges)),
            "contours": len(contours)
        }

    @staticmethod
    def detect_faces(path):
        if not os.path.exists(path):
            return {"error": f"File not found: {path}"}

        image = cv2.imread(path)

        if image is None:
            return {"error": f"Could not read image: {path}"}

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        faces = cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5
        )

        return {
            "tool": "detect_faces",
            "path": path,
            "face_count": len(faces),
            "faces": faces.tolist() if len(faces) > 0 else []
        }


TOOLS = {
    "analyze_image": VisionTools.analyze_image,
    "detect_faces": VisionTools.detect_faces
}


SYSTEM_PROMPT = """
You are a vision agent.

Available tools:
- analyze_image(path)
- detect_faces(path)

When a tool is needed, respond ONLY in JSON:

{
  "tool": "tool_name",
  "args": {
      "path": "image.jpg"
  }
}

Otherwise answer normally.
"""


context = [
    {"role": "system", "content": SYSTEM_PROMPT}
]


def call_llm(ctx):
    response = chat(
        model="llama3.2",
        messages=ctx
    )
    return response["message"]["content"]


def try_parse_tool_call(text):
    try:
        parsed = json.loads(text)

        if "tool" in parsed and "args" in parsed:
            return parsed

    except Exception:
        pass

    return None


def run_tool(tool_call):
    name = tool_call["tool"]
    args = tool_call["args"]

    if name not in TOOLS:
        return {"error": f"Unknown tool: {name}"}

    return TOOLS[name](**args)


def process(user_input):
    context.append({
        "role": "user",
        "content": user_input
    })

    response = call_llm(context)

    tool_call = try_parse_tool_call(response)

    if tool_call:
        tool_result = run_tool(tool_call)

        context.append({
            "role": "assistant",
            "content": response
        })

        context.append({
            "role": "tool",
            "content": json.dumps(tool_result)
        })

        final_response = call_llm(context)

        context.append({
            "role": "assistant",
            "content": final_response
        })

        return final_response

    context.append({
        "role": "assistant",
        "content": response
    })

    return response


def main():

    while True:
        line = input("> ").strip()

        if line.lower() in {"quit", "exit"}:
            break

        result = process(line)
        print(f">>> {result}\n")


if __name__ == "__main__":
    main()

