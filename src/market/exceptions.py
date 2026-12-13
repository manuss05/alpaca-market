"""
src/market/exceptions.py - Jerarquía común de excepciones de datos de mercado.

Proporciona clases de error desacopladas de las librerías externas de mercado
para garantizar un manejo uniforme y resiliente de fallos en el orquestador
de sincronización y en la interfaz de usuario.
"""


class MarketDataError(Exception):
    """Excepción base para todos los errores de clientes de datos de mercado."""
    pass


class AuthenticationError(MarketDataError):
    """Falta de credenciales, API keys inválidas o permisos insuficientes (HTTP 401/403)."""
    pass


class RateLimitError(MarketDataError):
    """Límite de peticiones de la API excedido tras agotar los reintentos (HTTP 429)."""
    pass


class SymbolNotFoundError(MarketDataError):
    """El símbolo solicitado no existe en el proveedor de mercado o ha sido deslistado."""
    pass


class NetworkError(MarketDataError):
    """Error de conectividad, caída de red, DNS o timeout de socket."""
    pass
