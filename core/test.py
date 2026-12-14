import os
# Forces Hugging Face to download everything to your E: drive
os.environ["HF_HOME"] = "E:/AI_Models_Cache" 
import base64
from io import BytesIO
from PIL import Image
from engine import PolyForgeEngine

def main():
    print("=" * 64)
    print("  PolyForge -- Hybrid Compute Pipeline")
    print("=" * 64)
    
    # Initialize the engine
    engine = PolyForgeEngine()
    
    # 1. Get the Asset Idea
    basic_idea = input("\n[1] Enter your 3D asset idea: ")
    
    # 2. Ask the User for the Compute Mode
    print("\n[2] Select Generation Quality:")
    print("    [F] Free Local   (RTX 3060 - Fast, Unlimited, Best for organics/props)")
    print("    [P] Premium API  (Tripo3D Cloud - Clean geometry, 1/Day Limit)")
    
    choice = input("\n    Choose mode (F/P): ").strip().upper()
    
    # Map their choice to our boolean flag
    use_premium = False
    if choice == 'P':
        use_premium = True
        print("\n>> 🚀 Premium Cloud Mode Selected. Verifying Quota...")
    else:
        print("\n>> 💻 Free Local Mode Selected. Warming up RTX 3060...")

    print("-" * 64)

    # 3. Run the pipeline, passing in their choice!
    for update in engine.generate_asset_stream(basic_idea, use_premium=use_premium):
        stage = update["stage"]
        status = update["status"]
        print(f"[Stage {stage}/4] {status}")

        if update["data"]:
            if "prompt" in update["data"]:
                print(f"\n Enhanced Prompt:\n{update['data']['prompt']}\n")
            
            if "image_base64" in update["data"]:
                print("Decoding 2D reference image...")
                img_data = base64.b64decode(update["data"]["image_base64"])
                img = Image.open(BytesIO(img_data))
                save_path = f"outputs/{basic_idea.replace(' ', '_')[:15]}_ref.png"
                img.save(save_path)
                print(f" Reference Image saved to: {save_path}\n")

            if "final_mesh" in update["data"] or "mesh_path" in update["data"]:
                mesh_loc = update["data"].get("final_mesh") or update["data"].get("mesh_path")
                print(f"\n BOOM! 3D Asset is ready!")
                print(f" Saved at: {os.path.abspath(mesh_loc)}\n")

if __name__ == "__main__":
    main()