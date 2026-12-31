"""Bounded public request schemas; secrets never appear in these models."""
from __future__ import annotations

from datetime import date
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True, allow_inf_nan=False)


class Observation(StrictModel):
    date: date
    value: float = Field(ge=0, le=1e12)


class KeywordData(StrictModel):
    keyword: str = Field(min_length=1, max_length=120)
    demand: float | None = Field(default=None, ge=0, le=1e12)
    competition: float | None = Field(default=None, ge=0, le=100)
    source: str = Field(min_length=3, max_length=180)
    country: str = Field(default='IN', pattern=r'^[A-Z]{2}$')
    language: Literal['en', 'te', 'hi'] = 'en'
    measured_on: date
    unit: Literal['monthly_searches', 'relative_index'] = 'monthly_searches'
    observations: list[Observation] = Field(default_factory=list, max_length=36)

    @model_validator(mode='after')
    def ordered(self):
        dates = [p.date for p in self.observations]
        if any(name in self.source.casefold() for name in ('youtube api', 'youtube data api', 'youtube analytics api')):
            raise ValueError('Restricted YouTube API metrics cannot be used as a keyword scoring dataset.')
        if dates != sorted(set(dates)):
            raise ValueError('Trend observations must use unique, ascending dates.')
        if self.measured_on > date.today() or any(day > date.today() for day in dates):
            raise ValueError('Measurement dates cannot be in the future.')
        if dates and dates[-1] > self.measured_on:
            raise ValueError('The measurement date must include the latest trend observation.')
        return self


class Segment(StrictModel):
    start: float = Field(ge=0, le=86400)
    end: float = Field(gt=0, le=86400)
    text: str = Field(min_length=1, max_length=1500)

    @model_validator(mode='after')
    def ordered(self):
        if self.end <= self.start:
            raise ValueError('Segment end must follow its start.')
        return self


class Brief(StrictModel):
    topic: str = Field(min_length=2, max_length=240)
    primary_keyword: str = Field(default='', max_length=100)
    secondary_keywords: list[str] = Field(default_factory=list, max_length=20)
    script: str = Field(default='', max_length=20000)
    category: str = Field(default='Education', max_length=80)
    audience: str = Field(default='General audience', max_length=100)
    country: str = Field(default='IN', pattern=r'^[A-Z]{2}$')
    language: Literal['en', 'te', 'hi'] = 'en'
    video_format: Literal['shorts', 'long'] = 'shorts'
    tone: Literal['clear', 'professional', 'friendly', 'energetic'] = 'clear'
    provider: Literal['rules', 'ollama', 'claude'] = 'rules'
    count: int = Field(default=12, ge=10, le=20)
    variation: int = Field(default=0, ge=0, le=10000)
    dataset: list[KeywordData] = Field(default_factory=list, max_length=200)
    discover_public_videos: bool = False
    timed_transcript: list[Segment] = Field(default_factory=list, max_length=500)
    duration: float | None = Field(default=None, gt=0, le=86400)
    component: Literal['all', 'titles', 'description', 'tags', 'keywords', 'hashtags', 'chapters', 'audience', 'cta'] = 'all'
    retain_history: bool = True

    @field_validator('secondary_keywords')
    @classmethod
    def keyword_lengths(cls, values):
        if any(not value.strip() or len(value) > 100 for value in values):
            raise ValueError('Each keyword must contain 1–100 characters.')
        return values

    @model_validator(mode='after')
    def timeline(self):
        previous = 0
        for segment in self.timed_transcript:
            if segment.start < previous or (self.duration is not None and segment.end > self.duration):
                raise ValueError('Timed transcript must be ordered, non-overlapping and inside the video duration.')
            previous = segment.end
        return self


class Metadata(StrictModel):
    topic: str = Field(default='', max_length=240)
    primary_keyword: str = Field(default='', max_length=100)
    secondary_keywords: list[str] = Field(default_factory=list, max_length=20)
    script: str = Field(default='', max_length=20000)
    language: Literal['en', 'te', 'hi'] = 'en'
    audience: str = Field(default='General audience', max_length=100)
    title: str = Field(default='', max_length=500)
    description: str = Field(default='', max_length=20000)
    tags: list[str] = Field(default_factory=list, max_length=100)

    @field_validator('tags', 'secondary_keywords')
    @classmethod
    def tag_lengths(cls, values):
        if any(len(value) > 200 for value in values):
            raise ValueError('Each tag or keyword must be at most 200 characters.')
        return values


class Project(StrictModel):
    name: str = Field(min_length=1, max_length=100)
    brief: Brief
    metadata: Metadata


class Feedback(StrictModel):
    project_id: str = Field(pattern=r'^[0-9a-f]{32}$')
    component: Literal['title', 'description', 'tags', 'keywords']
    rating: int = Field(ge=1, le=5)
    note: str = Field(default='', max_length=1000)
    consent_to_personalization: bool = False
