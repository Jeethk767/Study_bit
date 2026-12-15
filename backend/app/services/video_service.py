"""Optional plugin: YouTube videos related to an answer.

Off unless YOUTUBE_ENABLED=true. Uses the official YouTube Data API v3 (needs a free API key;
the default quota allows about 100 searches a day). The prototype's `youtube-search-python`
scraper is unmaintained and pinned an old httpx, so it isn't used.

Suggestions are searched with the answer's standalone question (not every question in the
chat, as the prototype did) and stored per answer, so each is fetched only once. They're
requested separately from the answer, so a slow or failing YouTube never delays or breaks chat.
"""

import logging
import uuid
from dataclasses import dataclass
from typing import Protocol

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.config import Settings
from app.core.errors import NotFoundError, ServiceUnavailableError
from app.models import AnswerStatus, Conversation, Message, MessageRole, MessageVideo, User

logger = logging.getLogger(__name__)


class VideoProviderError(Exception):
    pass


@dataclass(frozen=True)
class VideoData:
    video_id: str
    title: str
    channel: str | None


class VideoProvider(Protocol):
    def search(self, query: str, max_results: int) -> list[VideoData]: ...


class YouTubeDataApiProvider:
    SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"

    def __init__(self, api_key: str, timeout: float = 10.0):
        self.api_key = api_key
        self.timeout = timeout

    def search(self, query: str, max_results: int) -> list[VideoData]:
        params = {
            "part": "snippet",
            "type": "video",
            "q": query,
            "maxResults": max_results,
            "safeSearch": "strict",
            "relevanceLanguage": "en",
            "key": self.api_key,
        }
        try:
            response = httpx.get(self.SEARCH_URL, params=params, timeout=self.timeout)
            response.raise_for_status()
            items = response.json().get("items", [])
        except (httpx.HTTPError, ValueError) as exc:
            raise VideoProviderError(str(exc)) from exc
        videos = []
        for item in items:
            video_id = item.get("id", {}).get("videoId")
            snippet = item.get("snippet", {})
            if video_id:
                videos.append(VideoData(video_id, snippet.get("title", "")[:300], snippet.get("channelTitle")))
        return videos


def build_video_provider(settings: Settings) -> VideoProvider | None:
    if not settings.youtube_enabled:
        return None
    if settings.youtube_api_key is None:
        logger.warning("YOUTUBE_ENABLED is true but YOUTUBE_API_KEY is not set: video suggestions are off")
        return None
    return YouTubeDataApiProvider(settings.youtube_api_key.get_secret_value())


class VideoService:
    def __init__(self, session: Session, provider: VideoProvider | None, settings: Settings):
        self.session = session
        self.provider = provider
        self.settings = settings

    @property
    def enabled(self) -> bool:
        return self.provider is not None

    def videos_for(self, owner: User, message_id: uuid.UUID) -> list[MessageVideo]:
        message = self.session.scalar(
            select(Message)
            .join(Conversation, Conversation.id == Message.conversation_id)
            .where(Message.id == message_id, Conversation.owner_id == owner.id)
            .options(selectinload(Message.videos))
        )
        if message is None:
            raise NotFoundError("Message not found")
        if not self.enabled or message.role != MessageRole.ASSISTANT or message.status != AnswerStatus.ANSWERED:
            return []
        if message.videos:
            return list(message.videos)

        query = message.rewritten_query or self._question_before(message)
        if not query:
            return []
        try:
            found = self.provider.search(query, self.settings.youtube_max_results)  # type: ignore[union-attr]
        except VideoProviderError as exc:
            logger.warning("YouTube search failed: %s", exc)
            raise ServiceUnavailableError("Video suggestions are unavailable right now") from exc
        message.videos = [
            MessageVideo(rank=i, video_id=v.video_id, title=v.title or "Untitled", channel=v.channel)
            for i, v in enumerate(found, start=1)
        ]
        self.session.commit()
        return list(message.videos)

    def _question_before(self, message: Message) -> str | None:
        return self.session.scalar(
            select(Message.content)
            .where(
                Message.conversation_id == message.conversation_id,
                Message.role == MessageRole.USER,
                Message.created_at < message.created_at,
            )
            .order_by(Message.created_at.desc())
            .limit(1)
        )
