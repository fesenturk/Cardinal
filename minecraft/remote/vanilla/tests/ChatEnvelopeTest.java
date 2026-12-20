package local.cardinal.multiplayer;

import net.minecraft.network.chat.Component;

/** Offline checks using the installed game's actual component types. */
public final class ChatEnvelopeTest {
    public static void main(String[] args) {
        var incoming = Component.translatable("commands.message.display.incoming", "BirchPilot", "Meet at the gate?");
        var wrapped = Component.empty().append(Component.empty().append(incoming));
        if (RemoteGame.chatEnvelope(wrapped) != incoming) throw new AssertionError("Missed nested whisper");
        var publicLine = Component.translatable("chat.type.text", "BirchPilot", incoming);
        if (RemoteGame.chatEnvelope(publicLine) != publicLine) throw new AssertionError("Promoted public quotation");
        var copied = Component.literal("A quoted message: ").append(incoming);
        if (RemoteGame.chatEnvelope(copied) != copied) throw new AssertionError("Ignored a literal prefix");
        var siblings = Component.empty().append(incoming).append(Component.literal(" quoted"));
        if (RemoteGame.chatEnvelope(siblings) != siblings) throw new AssertionError("Ignored a literal suffix");
        if (!"msg".equals(RemoteGame.privateCommand("/msg"))) throw new AssertionError("Lost private alias");
        if (!"tell".equals(RemoteGame.privateCommand("/say"))) throw new AssertionError("Accepted public command");
        System.out.println("Passed six vanilla chat transport checks.");
    }
}
