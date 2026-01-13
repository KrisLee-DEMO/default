from typing import Dict, Any, Optional
from copy import deepcopy
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
import json
import os
import re
from core.llm_client import LLMClient

class StateManager:
    """
    状态管理器，负责分析新生成的章节内容，自动提取剧情摘要，并计算角色属性/背包物品的变更
    """

    @staticmethod
    def _deep_merge(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
        """
        递归合并字典：
        - dict：递归合并
        - list / 其他类型：patch 覆盖 base

        注意：列表的“并集合并/去重追加”需要在更高层做（见 _post_merge_union_lists），
        这里保持通用语义，避免误合并不该合并的数组。
        """
        if not isinstance(base, dict) or not isinstance(patch, dict):
            return deepcopy(patch)
        merged = deepcopy(base)
        for k, v in patch.items():
            if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
                merged[k] = StateManager._deep_merge(merged[k], v)
            else:
                merged[k] = deepcopy(v)
        return merged

    @staticmethod
    def _merge_inventory_items(
        existing: Any,
        new_items: Any,
    ) -> list:
        """
        将 legacy 输出的 items（字符串列表）合并进 protagonist.inventory（[{item, description}, ...]）。
        - 保留原有条目
        - 新条目去重追加
        """
        def _split_item_desc(text: str) -> Dict[str, str]:
            """
            将 "物品名 (描述)" / "物品名（描述）" 拆分为 {item, description}。
            如果没有括号，description 为空。
            """
            t = text.strip()
            m = re.match(r"^(.*?)\s*[（(]\s*(.*?)\s*[)）]\s*$", t)
            if m:
                item = (m.group(1) or "").strip()
                desc = (m.group(2) or "").strip()
                return {"item": item or t, "description": desc}
            return {"item": t, "description": ""}

        existing_list = existing if isinstance(existing, list) else []
        normalized_existing = []
        seen = set()
        for entry in existing_list:
            if isinstance(entry, dict) and "item" in entry:
                name = str(entry.get("item", "")).strip()
                if name and name not in seen:
                    seen.add(name)
                normalized_existing.append(entry)
            elif isinstance(entry, str):
                name = entry.strip()
                if name and name not in seen:
                    seen.add(name)
                    normalized_existing.append(_split_item_desc(name))

        if isinstance(new_items, dict) and "items" in new_items:
            new_items = new_items.get("items")
        if not isinstance(new_items, list):
            return normalized_existing

        for raw in new_items:
            if not isinstance(raw, str):
                continue
            name = raw.strip()
            if not name or name in seen:
                continue
            seen.add(name)
            normalized_existing.append(_split_item_desc(name))
        return normalized_existing

    @staticmethod
    def _legacy_to_patch(current_json: Dict[str, Any], legacy: Dict[str, Any]) -> Dict[str, Any]:
        """
        兼容旧/错误 schema（顶层 inventory/status/location/relations）：
        将其转换为对当前角色卡 schema 的补丁 patch，避免覆盖写坏。
        """
        patch: Dict[str, Any] = {"protagonist": {}}
        protagonist = current_json.get("protagonist", {}) if isinstance(current_json, dict) else {}

        # location -> protagonist.current_status.location
        if isinstance(legacy.get("location"), str) and legacy["location"].strip():
            patch["protagonist"].setdefault("current_status", {})
            patch["protagonist"]["current_status"]["location"] = legacy["location"].strip()

        # status -> protagonist.current_status.(hp/sanity/state_buffs)
        status = legacy.get("status")
        if isinstance(status, dict):
            patch["protagonist"].setdefault("current_status", {})
            if isinstance(status.get("hp"), str) and status["hp"].strip():
                patch["protagonist"]["current_status"]["hp"] = status["hp"].strip()
            if isinstance(status.get("sanity"), str) and status["sanity"].strip():
                patch["protagonist"]["current_status"]["sanity"] = status["sanity"].strip()
            buffs = status.get("buffs")
            if isinstance(buffs, list):
                # 这里不直接覆盖，而是“追加去重”
                existing_buffs = []
                if isinstance(protagonist, dict):
                    cs = protagonist.get("current_status", {})
                    if isinstance(cs, dict) and isinstance(cs.get("state_buffs"), list):
                        existing_buffs = [str(x) for x in cs.get("state_buffs", []) if str(x).strip()]
                incoming = [str(x).strip() for x in buffs if isinstance(x, (str, int, float)) and str(x).strip()]
                merged_buffs = []
                seen = set()
                for b in existing_buffs + incoming:
                    if b and b not in seen:
                        seen.add(b)
                        merged_buffs.append(b)
                patch["protagonist"]["current_status"]["state_buffs"] = merged_buffs

        # inventory.items -> protagonist.inventory append
        inv = legacy.get("inventory")
        if inv is not None:
            existing_inventory = []
            if isinstance(protagonist, dict) and isinstance(protagonist.get("inventory"), list):
                existing_inventory = protagonist.get("inventory")
            patch["protagonist"]["inventory"] = StateManager._merge_inventory_items(existing_inventory, inv)

        # relations -> protagonist.relations（新增字段，不破坏原结构）
        rel = legacy.get("relations")
        if isinstance(rel, dict) and rel:
            patch["protagonist"]["relations"] = rel

        # 如果 protagonist 为空 patch，则返回空 dict
        if patch.get("protagonist") == {}:
            return {}
        return patch

    @staticmethod
    def _normalize_state_schema(state: Dict[str, Any]) -> Dict[str, Any]:
        """
        对角色卡做轻量规范化（不改变语义，只修正明显的类型问题）：
        - protagonist.inventory: 允许字符串列表 -> 转为 [{item, description}]
        - protagonist.current_status.state_buffs: 强制为字符串列表并去空
        """
        if not isinstance(state, dict):
            return state
        protagonist = state.get("protagonist")
        if isinstance(protagonist, dict):
            inv = protagonist.get("inventory")
            if isinstance(inv, list):
                protagonist["inventory"] = StateManager._merge_inventory_items(inv, [])
            elif isinstance(inv, dict):
                # 防御：如果模型写成 {"items":[...]} 这种，转换
                protagonist["inventory"] = StateManager._merge_inventory_items([], inv)

            cs = protagonist.get("current_status")
            if isinstance(cs, dict):
                buffs = cs.get("state_buffs")
                if isinstance(buffs, list):
                    cleaned = []
                    seen = set()
                    for b in buffs:
                        s = str(b).strip()
                        if not s or s in seen:
                            continue
                        seen.add(s)
                        cleaned.append(s)
                    cs["state_buffs"] = cleaned
        return state

    @staticmethod
    def _union_str_list(existing: Any, incoming: Any) -> list:
        """
        将两个字符串数组做并集（保序、去重、去空）。
        """
        out = []
        seen = set()
        for src in (existing, incoming):
            if not isinstance(src, list):
                continue
            for x in src:
                s = str(x).strip()
                if not s or s in seen:
                    continue
                seen.add(s)
                out.append(s)
        return out

    @staticmethod
    def _post_merge_union_lists(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
        """
        针对已知“不可轻易丢失”的列表字段做后处理合并：
        - protagonist.current_status.state_buffs：并集去重（默认不删除旧 buff）
        - protagonist.inventory：并集去重（默认不删除旧物品；并补齐 item/description 结构）
        - factions.*.keywords / factions.*.known_members：并集去重（默认不删除旧条目）
        """
        if not isinstance(before, dict) or not isinstance(after, dict):
            return after

        # protagonist.state_buffs
        b_proto = before.get("protagonist") if isinstance(before.get("protagonist"), dict) else {}
        a_proto = after.get("protagonist") if isinstance(after.get("protagonist"), dict) else {}
        if isinstance(b_proto, dict) and isinstance(a_proto, dict):
            b_cs = b_proto.get("current_status") if isinstance(b_proto.get("current_status"), dict) else {}
            a_cs = a_proto.get("current_status") if isinstance(a_proto.get("current_status"), dict) else {}
            if isinstance(b_cs, dict) and isinstance(a_cs, dict):
                a_cs["state_buffs"] = StateManager._union_str_list(
                    b_cs.get("state_buffs"),
                    a_cs.get("state_buffs"),
                )

            # protagonist.inventory（结构化并集）
            a_proto["inventory"] = StateManager._merge_inventory_items(
                b_proto.get("inventory"),
                a_proto.get("inventory"),
            )

        # factions keywords / known_members
        b_factions = before.get("factions") if isinstance(before.get("factions"), dict) else {}
        a_factions = after.get("factions") if isinstance(after.get("factions"), dict) else {}
        if isinstance(b_factions, dict) and isinstance(a_factions, dict):
            for faction_key, a_val in a_factions.items():
                if not isinstance(a_val, dict):
                    continue
                b_val = b_factions.get(faction_key) if isinstance(b_factions.get(faction_key), dict) else {}
                a_val["keywords"] = StateManager._union_str_list(b_val.get("keywords"), a_val.get("keywords"))
                a_val["known_members"] = StateManager._union_str_list(b_val.get("known_members"), a_val.get("known_members"))

        return after
    
    def __init__(self, model="gemini-2.5-flash", api_key: Optional[str] = None, base_url: Optional[str] = None):
        """
        初始化状态管理器
        - 使用指定的模型
        - 复用现有代理配置（端口1087）
        - 使用固定Temperature=0.0，确保数据提取精准度
        
        Args:
            model: 用于分析状态的LLM模型
            api_key: API密钥
            base_url: API基础URL
        """
        # 确保代理配置生效
        PROXY_URL = "http://127.0.0.1:1087"
        os.environ["http_proxy"] = PROXY_URL
        os.environ["https_proxy"] = PROXY_URL
        os.environ["all_proxy"] = PROXY_URL
        
        # 初始化LLM客户端，使用指定模型、API密钥和base_url
        self.llm_client = LLMClient(
            api_key=api_key,
            base_url=base_url,
            model=model
        )
        
        # 设置JSON输出解析器
        self.json_parser = JsonOutputParser()
        
        # 构建强化提示词模板
        # 策略：强制模型输出与当前 characters.json 相同的 schema（或给出最小 patch），避免覆盖写坏角色卡
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", """你是一个严格的数据提取后端程序，不是聊天机器人。
你的唯一任务是接收小说章节，并**只输出**一个 JSON 对象，用于更新 `configs/characters.json`（角色卡/世界状态）。

 ❌ 禁止输出任何 Markdown 标记（如 ```json）。
 ❌ 禁止输出任何开场白或结束语。
❌ 禁止丢失当前 JSON 中已有的关键结构（例如 protagonist / factions / deceased_characters 等）。
✅ 未变更的字段必须原样保留（可复制粘贴当前 JSON 过去再做最小修改）。
✅ 只改“确实在最新章节中发生变化”的字段。
✅ **默认不允许删除**当前 JSON 中已有的条目（尤其是 inventory / state_buffs / factions.keywords / known_members）。除非章节里明确“丢失/消耗/解除”，否则只做追加或修改描述。"""),
            
            ("user", """### 参考数据
 **当前状态 JSON:**
 {current_json}
 
 **前情提要:**
 {recent_summaries}
 
 **最新章节文本:**
 ---------------------
 {chapter_text}
 ---------------------
 
### 任务：请输出一个 JSON（必须可被 json.loads 解析），包含：
1) chapter_summary：200字以内中文剧情摘要（仅叙述发生了什么，不要评价）
2) updated_state：一个“完整的、更新后的角色卡 JSON”，结构必须与【当前状态 JSON】保持一致（在其基础上做最小修改）
3) change_log：字符串数组，简要列出你修改了哪些路径（例如：["protagonist.current_status.location: A -> B", "..."]）

### 结构化更新规则（非常重要）
- 你必须保留顶层结构（例如 protagonist / factions / deceased_characters 等），不要把角色卡改成只有 inventory/status/location/relations 的小 JSON。
- 关于“主角当前状态”：
  - 地点写入：updated_state.protagonist.current_status.location（字符串）
  - 生命/精神写入：updated_state.protagonist.current_status.hp / sanity（字符串即可）
  - 状态增益写入：updated_state.protagonist.current_status.state_buffs（字符串数组；新增条目可追加，尽量不要删旧条目，除非剧情明确解除）
- 关于“背包/随身物品”：
  - 维护：updated_state.protagonist.inventory（数组，元素必须是对象，且必须包含字段 item 与 description）
  - 不要把 inventory 简化成 ["物品1","物品2"] 这种字符串列表
  - 如果物品描述不确定，description 允许为空字符串
- 关于“新增人物/阵营关系”：
  - 尽量把信息写进已有字段；如果当前 JSON 没有合适字段，可以在 updated_state.protagonist 下新增一个 relations 字段（对象），但不要破坏原有结构。
- 严禁编造：如果章节里没有明确出现的物品/人物/地点，不要新增。
 - 严禁“覆盖式改写”：你必须保留旧 inventory 条目并在其基础上追加/补充；不要遗漏原有物品。

输出示例（仅示例，字段请以当前 JSON 为准；注意：此处不使用花括号示例，避免模板变量冲突）：
- chapter_summary: "......"
- updated_state: <这里必须是完整角色卡对象，结构与当前状态 JSON 一致>
- change_log: ["..."]

请直接输出 JSON：
 """)
        ])
    
    def analyze_and_archive(self, chapter_text: str, current_json_data: Dict[str, Any], recent_summaries: str = "") -> Dict[str, Any]:
        """
        分析新章节内容，生成更新后的状态
        
        Args:
            chapter_text: 新生成的章节内容
            current_json_data: 当前的角色状态JSON数据
            recent_summaries: 最近多章摘要文本
            
        Returns:
            包含更新后的状态和摘要的字典
            格式：{"new_state": Dict, "summary": str, "error": Optional[str]}
        """
        max_retries = 3
        retry_count = 0
        
        while retry_count < max_retries:
            try:
                # 初始化原始响应变量，防止异常时未定义
                raw_response = ""
                
                # 将当前JSON数据转换为字符串
                current_json_str = json.dumps(current_json_data, ensure_ascii=False, indent=2)
                
                # 构建完整提示词，添加格式指令
                prompt = self.prompt_template.format(
                    format_instructions=self.json_parser.get_format_instructions(),
                    current_json=current_json_str,
                    recent_summaries=recent_summaries or "无",
                    chapter_text=chapter_text
                )
                
                # 调用LLM生成分析结果
                # 使用非流式生成，因为我们需要完整的JSON响应
                response_text, usage_info = self.llm_client.generate(
                    system_prompt="",
                    user_prompt=prompt,
                    temperature=0.0,
                    max_tokens=2000,
                    stream=False
                )
                
                # 保存原始响应文本用于调试
                raw_response = response_text

                default_payload_template = {
                    "chapter_summary": "",
                    "updated_state": deepcopy(current_json_data) if isinstance(current_json_data, dict) else {},
                    "change_log": []
                }
                
                # 增强的响应文本清理
                response_text = response_text.strip()
                
                # 移除代码块标记（更强大的清理逻辑）
                # 移除 ```json 和 ``` 以及前后空格
                cleaned_content = response_text.replace("```json", "").replace("```", "").strip()
                # 处理可能的其他标记
                if cleaned_content.startswith("json"):
                    cleaned_content = cleaned_content[4:].strip()
                # 更新response_text为清理后的内容
                response_text = cleaned_content
                
                # 确保是 JSON 对象
                if response_text.startswith("{"):
                    if not response_text.endswith("}"):
                        last_brace = response_text.rfind("}")
                        if last_brace != -1:
                            response_text = response_text[: last_brace + 1]
                else:
                    # 不是 JSON：视为“只返回了摘要文本”，包装成默认 payload
                    summary_text = response_text.replace("\n", " ").strip()
                    fallback_payload = deepcopy(default_payload_template)
                    fallback_payload["chapter_summary"] = summary_text
                    response_text = json.dumps(fallback_payload, ensure_ascii=False)
                
                # 增强的JSON解析逻辑
                parsed_result = None
                
                # 第一次尝试：直接使用json.loads解析
                try:
                    parsed_result = json.loads(response_text)
                except json.JSONDecodeError:
                    print(f"第一次解析失败，尝试清理响应文本：{response_text}")
                    
                    # 第二次尝试：清理响应文本后再解析
                    try:
                        # 移除所有换行符和多余空格
                        clean_response = response_text.replace('\n', '').strip()
                        # 尝试添加缺失的JSON结构
                        if clean_response.startswith('"chapter_summary"'):
                            # 构建完整的JSON结构
                            clean_response = f'{{{clean_response}, "inventory": {{}}, "status": {{}}, "location": "", "relations": {{}}}}'
                        parsed_result = json.loads(clean_response)
                    except json.JSONDecodeError:
                        print(f"第二次解析失败，尝试使用默认JSON结构")
                        
                        # 第三次尝试：使用LangChain的解析器
                        try:
                            parsed_result = self.json_parser.parse(response_text)
                        except Exception:
                            # 所有解析都失败，使用默认 payload（保持原角色卡不变）
                            print("所有解析都失败，使用默认 payload")
                            parsed_result = deepcopy(default_payload_template)
                
                # 验证必要字段存在，添加备用生成机制
                if not parsed_result:
                    parsed_result = deepcopy(default_payload_template)
                
                # 兼容：如果模型直接返回 legacy schema（顶层 inventory/status/location/relations）
                is_legacy_schema = (
                    isinstance(parsed_result, dict)
                    and "updated_state" not in parsed_result
                    and any(k in parsed_result for k in ("inventory", "status", "location", "relations"))
                )

                # chapter_summary 兜底
                if "chapter_summary" not in parsed_result or not str(parsed_result.get("chapter_summary", "")).strip():
                    # 尝试自动生成摘要
                    try:
                        # 使用LLM客户端生成摘要
                        summary_response, usage_info = self.llm_client.generate(
                            system_prompt="你是一个专业的小说编辑，请为以下小说章节生成一个简洁的摘要，不超过200字。",
                            user_prompt=chapter_text,
                            temperature=0.3,
                            max_tokens=200,
                            stream=False
                        )
                        parsed_result["chapter_summary"] = summary_response.strip()
                        print(f"自动生成的摘要: {parsed_result['chapter_summary']}")
                    except Exception as e:
                        print(f"自动生成摘要失败: {e}")
                        parsed_result["chapter_summary"] = "本章讲述了角色的主要活动和情节发展。"

                # 产出 updated_state（尽最大努力保证不破坏当前 schema）
                before_state: Dict[str, Any] = deepcopy(current_json_data) if isinstance(current_json_data, dict) else {}
                updated_state: Dict[str, Any] = deepcopy(before_state)
                change_log = parsed_result.get("change_log", [])

                if is_legacy_schema:
                    patch = self._legacy_to_patch(updated_state, parsed_result)
                    if patch:
                        updated_state = self._deep_merge(updated_state, patch)
                        if not isinstance(change_log, list):
                            change_log = []
                        change_log = list(change_log) + ["(兼容模式) 将 legacy 输出映射并合并进 protagonist.*"]
                else:
                    candidate = parsed_result.get("updated_state") if isinstance(parsed_result, dict) else None
                    if isinstance(candidate, dict) and candidate:
                        # 兼容：candidate 若仍是 legacy schema，则先转 patch 再合并
                        candidate_is_legacy = (
                            "updated_state" not in candidate
                            and any(k in candidate for k in ("inventory", "status", "location", "relations"))
                            and not any(k in candidate for k in ("protagonist", "factions", "deceased_characters"))
                        )
                        if candidate_is_legacy:
                            patch = self._legacy_to_patch(updated_state, candidate)
                            if patch:
                                updated_state = self._deep_merge(updated_state, patch)
                                if not isinstance(change_log, list):
                                    change_log = []
                                change_log = list(change_log) + ["(兼容模式) updated_state 为 legacy schema，已映射并合并进 protagonist.*"]
                        else:
                        # 当 candidate 是“完整结果”或“同 schema patch”时，递归合并
                            updated_state = self._deep_merge(updated_state, candidate)
                    else:
                        # candidate 缺失：保持 current_json_data 不变
                        if not isinstance(change_log, list):
                            change_log = []
                        change_log = list(change_log) + ["未检测到有效 updated_state，已保持当前角色卡不变"]

                chapter_summary = str(parsed_result.get("chapter_summary", "")).strip()
                if not chapter_summary:
                    chapter_summary = "本章讲述了角色的主要活动和情节发展。"

                # 最终规范化，避免常见类型写错
                updated_state = self._normalize_state_schema(updated_state)
                # 对关键列表字段做“并集后处理”，防止模型覆盖导致旧信息丢失
                updated_state = self._post_merge_union_lists(before_state, updated_state)

                return {
                    "new_state": updated_state,
                    "summary": chapter_summary,
                    "change_log": change_log if isinstance(change_log, list) else [],
                    "error": None
                }
                
            except json.JSONDecodeError as e:
                # JSON解析失败
                retry_count += 1
                if retry_count >= max_retries:
                    return {
                        "new_state": current_json_data,
                        "summary": "",
                        "error": f"JSON解析失败：{str(e)}。原始响应：{raw_response[:200]}..."
                    }
                # 短暂延迟后重试
                import time
                time.sleep(1)
            except ValueError as e:
                # 缺少必要字段或格式错误
                retry_count += 1
                if retry_count >= max_retries:
                    return {
                        "new_state": current_json_data,
                        "summary": "",
                        "error": f"格式错误：{str(e)}。原始响应：{raw_response[:200]}..."
                    }
                import time
                time.sleep(1)
            except Exception as e:
                # 其他异常
                retry_count += 1
                if retry_count >= max_retries:
                    # 尝试生成默认摘要
                    try:
                        summary_response, usage_info = self.llm_client.generate(
                            system_prompt="你是一个专业的小说编辑，请为以下小说章节生成一个简洁的摘要，不超过200字。",
                            user_prompt=chapter_text,
                            temperature=0.3,
                            max_tokens=200,
                            stream=False
                        )
                        default_summary = summary_response.strip()
                    except:
                        default_summary = "本章讲述了角色的主要活动和情节发展。"
                    
                    return {
                        "new_state": current_json_data,  # 返回原始状态（绝不返回空 dict 覆盖文件）
                        "summary": default_summary,
                        "error": f"分析失败：{str(e)}。原始响应：{raw_response[:200]}..."
                    }
                import time
                time.sleep(1)
        
        # 所有重试都失败
        # 尝试生成默认摘要
        try:
            summary_response, usage_info = self.llm_client.generate(
                system_prompt="你是一个专业的小说编辑，请为以下小说章节生成一个简洁的摘要，不超过200字。",
                user_prompt=chapter_text,
                temperature=0.3,
                max_tokens=200,
                stream=False
            )
            default_summary = summary_response.strip()
        except:
            default_summary = "本章讲述了角色的主要活动和情节发展。"
        
        return {
            "new_state": current_json_data,  # 返回原始状态（绝不返回空 dict 覆盖文件）
            "summary": default_summary,
            "error": f"分析失败：所有重试均失败"
        }
