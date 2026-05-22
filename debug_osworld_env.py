from gui_agent.osworld.env_adapter import OSWorldEnvAdapter

def make_osworld_env():
    raise NotImplementedError("여기에 실제 OSWorld env 생성 코드 넣기")

def main():
    env = make_osworld_env()
    env_adapter = OSWorldEnvAdapter(env, tmp_dir="_tmp_gui_agent", verbose=True)

    reset_data = env_adapter.reset()
    print("task:", reset_data["task"])

    meta = env_adapter.save_current_screenshot("test")
    print("saved screenshot:", meta)

if __name__ == "__main__":
    main()