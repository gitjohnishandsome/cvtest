import os
from psycopg import connect
from dotenv import load_dotenv

load_dotenv()


def get_connection():
    return connect(
        dbname=os.getenv("DB_NAME", "postgres"),
        user=os.getenv("DB_USER", "postgres"),
        password=os.getenv("DB_PASSWORD", ""),
        host=os.getenv("DB_HOST", "localhost"),
        port=os.getenv("DB_PORT", "5432"),
    )


def main():
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT version();")
                print("Connected successfully.")
                print(cur.fetchone()[0])
    except Exception as exc:
        print(f"Connection failed: {exc}")
        print("Please set DB_HOST, DB_PORT, DB_NAME, DB_USER, and DB_PASSWORD in .env or your environment.")
        raise


if __name__ == "__main__":
    main()