
import config

def main():
    print("=" * 50)
    print("       MULTI-MODAL AI SYSTEM")
    print("=" * 50)

    print("Project Version:", config.APP_VERSION)
    print("Image Size:", config.IMAGE_SIZE)
    print("Audio Sample Rate:", config.AUDIO_SAMPLE_RATE)
    print("Pose Features:", config.POSE_FEATURES)

    print("\nProject is ready for development!")

if __name__ == "__main__":
    main()
