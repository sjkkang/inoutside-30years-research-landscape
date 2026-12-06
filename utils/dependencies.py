"""
의존성 체크 유틸리티
각 스크립트에서 import하여 사용
"""

import sys
from importlib import import_module
from typing import List, Tuple, Optional


def check_dependencies(
    required: List[Tuple[str, str, Optional[str]]],
    script_name: str = ""
) -> bool:
    """
    필수 패키지 설치 여부 확인
    
    Args:
        required: [(패키지명, import명, 최소버전), ...]
                  예: [("kiwipiepy", "kiwipiepy", "0.16.0")]
        script_name: 호출 스크립트 이름 (에러 메시지용)
    
    Returns:
        True if all dependencies are met
    
    Raises:
        SystemExit if missing dependencies
    """
    missing = []
    version_mismatch = []
    
    for pkg_name, import_name, min_version in required:
        try:
            mod = import_module(import_name)
            if min_version:
                installed_version = getattr(mod, "__version__", "unknown")
                if installed_version != "unknown":
                    from packaging import version
                    if version.parse(installed_version) < version.parse(min_version):
                        version_mismatch.append(
                            f"  - {pkg_name}: 설치됨 {installed_version}, 필요 >={min_version}"
                        )
        except ImportError:
            missing.append(f"  - {pkg_name}")
    
    if missing or version_mismatch:
        print("\n" + "=" * 60)
        print(f"❌ 의존성 오류 [{script_name}]")
        print("=" * 60)
        
        if missing:
            print("\n누락된 패키지:")
            print("\n".join(missing))
        
        if version_mismatch:
            print("\n버전 불일치:")
            print("\n".join(version_mismatch))
        
        print("\n해결 방법:")
        print("  1. 가상환경 활성화: source .venv/bin/activate")
        print("  2. 의존성 설치:     pip install -r requirements.txt")
        print("  또는 개별 설치:")
        for pkg_name, _, _ in required:
            if any(pkg_name in m for m in missing):
                print(f"     pip install {pkg_name}")
        print("=" * 60 + "\n")
        
        sys.exit(1)
    
    return True


# 스크립트별 필수 의존성 정의
DEPS_TOPIC_MODELING = [
    ("kiwipiepy", "kiwipiepy", "0.16.0"),
    ("bertopic", "bertopic", "0.15.0"),
    ("sentence-transformers", "sentence_transformers", "2.2.0"),
    ("pandas", "pandas", "2.0.0"),
    ("numpy", "numpy", "1.24.0"),
    ("hdbscan", "hdbscan", None),
    ("umap-learn", "umap", None),
    ("scikit-learn", "sklearn", None),
    ("tqdm", "tqdm", None),
]

DEPS_VISUALIZATION = [
    ("plotly", "plotly", "5.15.0"),
    ("pandas", "pandas", "2.0.0"),
    ("pyvis", "pyvis", None),
]

DEPS_NETWORK = [
    ("networkx", "networkx", "3.1"),
    ("pandas", "pandas", "2.0.0"),
    ("numpy", "numpy", None),
]

DEPS_NOUN_EXTRACTION = [
    ("kiwipiepy", "kiwipiepy", "0.16.0"),
    ("pandas", "pandas", "2.0.0"),
    ("tqdm", "tqdm", None),
]

DEPS_BASIC = [
    ("pandas", "pandas", "2.0.0"),
    ("tqdm", "tqdm", None),
]


def check_topic_modeling_deps():
    """토픽 모델링 스크립트용 의존성 체크"""
    check_dependencies(DEPS_TOPIC_MODELING, "03_topic_modeling_bertopic.py")


def check_visualization_deps():
    """시각화 스크립트용 의존성 체크"""
    check_dependencies(DEPS_VISUALIZATION, "visualization")


def check_network_deps():
    """네트워크 분석 스크립트용 의존성 체크"""
    check_dependencies(DEPS_NETWORK, "network_analysis")


def check_noun_extraction_deps():
    """명사 추출 스크립트용 의존성 체크"""
    check_dependencies(DEPS_NOUN_EXTRACTION, "noun_extraction")


def check_basic_deps():
    """기본 스크립트용 의존성 체크"""
    check_dependencies(DEPS_BASIC, "basic")


if __name__ == "__main__":
    # 테스트: 모든 의존성 체크
    print("의존성 체크 테스트...")
    
    all_deps = set()
    for deps in [DEPS_TOPIC_MODELING, DEPS_VISUALIZATION, DEPS_NETWORK, DEPS_NOUN_EXTRACTION]:
        for pkg in deps:
            all_deps.add(pkg)
    
    check_dependencies(list(all_deps), "전체 프로젝트")
    print("✅ 모든 의존성이 설치되어 있습니다!")
