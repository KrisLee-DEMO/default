import os
from typing import List, Optional

from git import Repo, GitCommandError
from git.exc import InvalidGitRepositoryError, NoSuchPathError


class GitManager:
    """
    负责管理项目内的 Git 操作，提供初始化与自动提交等能力。
    """

    def __init__(
        self,
        repo_path: str,
        default_user: str = "AI Writer",
        default_email: str = "ai-writer@example.com",
    ):
        self.repo_path = repo_path
        self.default_user = default_user
        self.default_email = default_email
        self.repo = self._init_or_load_repo()
        self._ensure_user_config()

    def _init_or_load_repo(self) -> Repo:
        """
        如果当前目录不是 Git 仓库，则自动初始化一个新的仓库。
        """
        try:
            return Repo(self.repo_path)
        except (InvalidGitRepositoryError, NoSuchPathError):
            return Repo.init(self.repo_path)

    def _ensure_user_config(self) -> None:
        """
        确保仓库拥有提交所需的用户名和邮箱配置。
        """
        try:
            reader = self.repo.config_reader()
            has_name = reader.has_option("user", "name")
            has_email = reader.has_option("user", "email")
        except Exception:
            has_name = False
            has_email = False

        if has_name and has_email:
            return

        writer = self.repo.config_writer()
        if not has_name:
            writer.set_value("user", "name", self.default_user)
        if not has_email:
            writer.set_value("user", "email", self.default_email)
        writer.release()

    def commit_changes(
        self,
        file_paths: List[str],
        commit_message: str,
    ) -> Optional[str]:
        """
        将指定文件提交到 Git。

        Args:
            file_paths: 需要提交的文件路径列表
            commit_message: Git 提交信息

        Returns:
            提交的 commit hash，若无变更或提交失败则返回 False
        """
        if not file_paths:
            return False

        # 过滤不存在的文件，并统一转换为相对路径，避免 add 失败
        normalized_paths = []
        for path in file_paths:
            if not path:
                continue
            abs_path = os.path.abspath(path)
            if os.path.exists(abs_path):
                rel_path = os.path.relpath(abs_path, self.repo_path)
                normalized_paths.append(rel_path)

        if not normalized_paths:
            return False

        try:
            self.repo.index.add(normalized_paths)
        except GitCommandError:
            return False

        try:
            has_changes = True
            if self.repo.head.is_valid():
                has_changes = bool(self.repo.index.diff("HEAD"))
            if not has_changes:
                return False
        except Exception:
            # 如果 HEAD 不存在（首次提交），直接继续执行
            pass

        try:
            commit = self.repo.index.commit(commit_message)
            return commit.hexsha
        except GitCommandError:
            return False
