"""Read-only Lingorank MCP server.

Run from the repository root:
    uv run --project backend python backend/mcp/server.py --transport stdio
    uv run --project backend python backend/mcp/server.py --transport streamable-http
"""

import argparse
import base64
from datetime import datetime
import json
from pydantic_settings import BaseSettings
from sqlalchemy import URL, create_engine, text
from mcp.server.mcpserver import MCPServer


class DatabaseSettings(BaseSettings):
    db_host: str
    db_name: str
    db_user: str
    db_password: str
    db_port: int = 5432

    @property
    def url(self) -> URL:
        return URL.create(
            "postgresql+psycopg",
            username=self.db_user,
            password=self.db_password,
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        )


engine = create_engine(DatabaseSettings().url, pool_pre_ping=True)
server = MCPServer(
    name="lingorank-rss",
    instructions=(
        "Read-only access to shared RSS feeds and articles in Lingorank. "
        "No authentication is used. Do not modify data."
    ),
)


def _json(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, default=str)


def _encode_cursor(published_at: datetime, item_id: int) -> str:
    raw = f"{published_at.isoformat()}|{item_id}".encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _decode_cursor(cursor: str) -> tuple[datetime, int]:
    raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)).decode()
    timestamp, item_id = raw.rsplit("|", 1)
    return datetime.fromisoformat(timestamp), int(item_id)


@server.tool()
def list_feeds() -> str:
    """List every RSS feed known to Lingorank, including feeds with no subscribers."""
    with engine.connect() as connection:
        rows = connection.execute(
            text(
                """
                SELECT id, url, title, site_url, last_fetched_at, last_error,
                       error_count
                FROM feeds
                ORDER BY title NULLS LAST, id
                """
            )
        ).mappings()
        return _json([dict(row) for row in rows])


@server.tool()
def list_items(
    feed_id: int | None = None,
    since: str | None = None,
    q: str | None = None,
    limit: int = 20,
    cursor: str | None = None,
) -> str:
    """List shared RSS articles, newest first, with optional feed/date/text filters.

    `since` is an ISO-8601 timestamp. `q` searches title and content. `limit`
    is capped at 100. Pass `next_cursor` from a previous result to continue.
    """
    limit = max(1, min(limit, 100))
    conditions: list[str] = []
    params: dict[str, object] = {"limit": limit + 1}
    if feed_id is not None:
        conditions.append("i.feed_id = :feed_id")
        params["feed_id"] = feed_id
    if since:
        try:
            params["since"] = datetime.fromisoformat(since.replace("Z", "+00:00"))
        except ValueError:
            return _json({"error": "`since` must be an ISO-8601 datetime."})
        conditions.append("i.published_at >= :since")
    if q:
        conditions.append("(i.title ILIKE :query OR i.content ILIKE :query)")
        params["query"] = f"%{q}%"
    if cursor:
        try:
            timestamp, item_id = _decode_cursor(cursor)
        except (ValueError, UnicodeDecodeError):
            return _json({"error": "Invalid cursor."})
        conditions.append(
            "(i.published_at < :cursor_time OR "
            "(i.published_at = :cursor_time AND i.id < :cursor_id))"
        )
        params.update(cursor_time=timestamp, cursor_id=item_id)
    where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    with engine.connect() as connection:
        rows = list(
            connection.execute(
                text(
                    f"""
                    SELECT i.id, i.feed_id, f.title AS feed_title, i.url, i.title,
                           i.cefr_estimated, i.author, i.published_at,
                           LEFT(COALESCE(i.content, ''), 300) AS excerpt
                    FROM items AS i
                    JOIN feeds AS f ON f.id = i.feed_id
                    {where}
                    ORDER BY i.published_at DESC, i.id DESC
                    LIMIT :limit
                    """
                ),
                params,
            ).mappings()
        )
    has_more = len(rows) > limit
    visible = rows[:limit]
    next_cursor = (
        _encode_cursor(visible[-1]["published_at"], visible[-1]["id"])
        if has_more
        else None
    )
    return _json({"items": [dict(row) for row in visible], "next_cursor": next_cursor})


@server.tool()
def get_item(item_id: int) -> str:
    """Get one article, including its complete stored content."""
    with engine.connect() as connection:
        row = connection.execute(
            text(
                """
                SELECT i.id, i.feed_id, f.title AS feed_title, i.url, i.title,
                       i.cefr_estimated, i.author, i.published_at, i.content
                FROM items AS i
                JOIN feeds AS f ON f.id = i.feed_id
                WHERE i.id = :item_id
                """
            ),
            {"item_id": item_id},
        ).mappings().one_or_none()
    return _json(dict(row) if row else {"error": "Article not found."})


def main() -> None:
    parser = argparse.ArgumentParser(description="Lingorank read-only MCP server")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="stdio for script-launched clients, streamable-http for a running server",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.transport == "stdio":
        server.run(transport="stdio")
    else:
        server.run(
            transport="streamable-http",
            host=args.host,
            port=args.port,
            streamable_http_path="/mcp",
        )


if __name__ == "__main__":
    main()
