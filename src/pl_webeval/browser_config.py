"""
Page classification helpers for PL_WebEval.

PL_WebEval opens pages in a standard browser session started by the bundled
Playwright MCP server, with the browser's own user agent. It does not change
the user agent, add HTTP headers or inject scripts to hide automation.

The helpers below only classify a page that has already loaded: a network
error page, or a bot-check page (CAPTCHA, browser check, access denied).
A test that lands on a bot-check page is recorded as 'blocked' and skipped.
"""

from typing import List


class BrowserConfig:
    """Indicators used to recognise network error pages and bot-check pages."""

    # Error page indicators that suggest unreachable website (not bot detection)
    ERROR_INDICATORS: List[str] = [
        # Chrome/Chromium network errors
        "ERR_NAME_NOT_RESOLVED",
        "ERR_CONNECTION_REFUSED",
        "ERR_CONNECTION_TIMED_OUT",
        "ERR_ADDRESS_UNREACHABLE",
        "ERR_CONNECTION_RESET",
        "ERR_INTERNET_DISCONNECTED",
        "ERR_NETWORK_ACCESS_DENIED",
        "ERR_NAME_RESOLUTION_FAILED",
        "ERR_FAILED",
        "DNS_PROBE_FINISHED",
        "This site can't be reached",
        "took too long to respond",
        "The connection was reset",
        "ERR_CERT_AUTHORITY_INVALID",

        # Firefox network errors
        "Server not found",
        "Unable to connect",
        "The connection has timed out",

        # Server errors (might be temporary)
        "502 Bad Gateway",
        "503 Service Unavailable",
        "504 Gateway Timeout",
    ]

    # Text that suggests the site is showing a bot check instead of its normal content.
    # Used for detection only: such a test is recorded as 'blocked' and skipped.
    BOT_DETECTION_INDICATORS: List[str] = [
        # CAPTCHA systems
        "captcha",
        "CAPTCHA",
        "reCAPTCHA",
        "hCaptcha",
        "FunCaptcha",
        "GeeTest",

        # Cloudflare protection
        "Cloudflare",
        "cf-browser-verification",
        "Checking your browser",
        "Please wait while we check your browser",
        "DDoS protection by Cloudflare",
        "Ray ID:",
        "cf_clearance",

        # Generic bot detection
        "Access denied",
        "Access Denied",
        "ACCESS DENIED",
        "403 Forbidden",
        "Bot detection",
        "Security check",
        "One more step",
        "Verify you are human",
        "Please verify you are human",
        "Prove you are human",
        "I'm not a robot",
        "Please complete the security check",
        "Enable JavaScript",
        "Enable cookies",
        "Browser verification",
        "Suspicious activity",
        "Automated access",
        "Rate limited",
        "Too many requests",

        # Specific protection services
        "PerimeterX",
        "DataDome",
        "Imperva",
        "Akamai",
        "Sucuri",
        "AWS WAF",
        "Barracuda",

        # JavaScript challenges
        "Please enable JavaScript",
        "JavaScript is disabled",
        "This website requires JavaScript",
    ]

    @staticmethod
    def is_error_page(html_content: str, screenshot_text: str = "") -> bool:
        """
        Check if the page content indicates an error or unreachable website.
        This is different from bot detection - these are actual network/DNS errors.

        Args:
            html_content: HTML content of the page
            screenshot_text: Any text extracted from screenshot

        Returns:
            True if error page detected, False otherwise
        """
        combined_content = (html_content + " " + screenshot_text).lower()

        # Check for network error indicators only (not bot detection)
        for indicator in BrowserConfig.ERROR_INDICATORS:
            if indicator.lower() in combined_content:
                # Double check it's not a bot-check page that looks like an error
                is_bot = False
                for bot_indicator in BrowserConfig.BOT_DETECTION_INDICATORS:
                    if bot_indicator.lower() in combined_content:
                        is_bot = True
                        break
                if not is_bot:
                    return True

        # Check for empty or minimal HTML that suggests failure
        if len(html_content.strip()) < 100:
            # But not if it's a redirect or loading page
            if "redirect" not in combined_content and "loading" not in combined_content:
                return True

        # Check for browser's default error page structure
        if "chrome-error://" in combined_content or "about:neterror" in combined_content:
            return True

        return False

    @staticmethod
    def is_bot_detection_page(html_content: str, screenshot_text: str = "") -> bool:
        """
        Check if the page shows a bot check (not a network error).

        Args:
            html_content: HTML content of the page
            screenshot_text: Any text extracted from screenshot

        Returns:
            True if a bot check is detected, False otherwise
        """
        combined_content = (html_content + " " + screenshot_text).lower()

        for indicator in BrowserConfig.BOT_DETECTION_INDICATORS:
            if indicator.lower() in combined_content:
                return True

        return False
