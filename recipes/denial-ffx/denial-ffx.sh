# Expose Denial FidelityFX Wine/Proton builtin shims both natively and inside
# SteamLinuxRuntime pressure-vessel containers.
if [ -d /usr/lib/denial-ffx/x86_64-windows ]; then
	case ":${WINEDLLPATH:-}:" in
		*:/usr/lib/denial-ffx:*) ;;
		*) export WINEDLLPATH="/usr/lib/denial-ffx:/run/host/usr/lib/denial-ffx${WINEDLLPATH:+:$WINEDLLPATH}" ;;
	esac
	case ";${WINEDLLOVERRIDES:-};" in
		*";amd_fidelityfx_upscaler_dx12="*) ;;
		*) export WINEDLLOVERRIDES="amd_fidelityfx_upscaler_dx12=b,n;amd_fidelityfx_framegeneration_dx12=b,n${WINEDLLOVERRIDES:+;$WINEDLLOVERRIDES}" ;;
	esac
fi
